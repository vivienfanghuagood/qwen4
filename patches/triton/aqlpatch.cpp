// HSA tools lib (HSA_TOOLS_LIB=libaqlpatch.so). Keeps normal hardware queues; wraps the doorbell stores
// so that, before a GPU queue's doorbell rings, the newly written kernel dispatch packets get their acquire
// fence scope rewritten (AGENT -> NONE). AQLP_MODE: 0 count only, 1 every kernel packet,
// 2 only kernel packets that directly follow a kernel packet in the same queue,
// 3 only kernels whose code starts with buffer_gl0_inv; buffer_gl1_inv; s_dcache_inv (found by scanning loaded ELFs).
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_api_trace.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <execinfo.h>
#include <elf.h>
#include <dlfcn.h>
#include <link.h>
#include <rocprofiler-sdk/rocprofiler.h>
#include <rocprofiler-sdk/registration.h>
#include <string>
#include <unordered_set>
#include <signal.h>
#include <unistd.h>
static CoreApiTable orig_core;
static int mode = 2;
static std::atomic<uint64_t> n_kern{0}, n_patched{0}, n_bells{0};
struct Q { hsa_queue_t* q; uint64_t doorbell; uint64_t next; int prev_kernel; bool live; };
static Q qs[64]; static std::atomic<int> nq{0}; static std::mutex mu;

static std::mutex amu;
static std::unordered_set<std::string> marked, unmarked;
static std::unordered_set<uint64_t> allowed;
static std::atomic<uint64_t> n_marked{0}, n_unmarked{0}, n_allowed{0};
static const uint8_t INV_SEQ[24] = {0,0,0xac,0xe0,0,0,0,0, 0,0,0xb0,0xe0,0,0,0,0, 0,0,0x84,0xf4,0,0,0,0};
static void scan_elf(const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  if (n < sizeof(Elf64_Ehdr) || memcmp(b, ELFMAG, SELFMAG) || b[EI_CLASS] != ELFCLASS64) return;
  const Elf64_Ehdr* eh = (const Elf64_Ehdr*)b;
  if (eh->e_shoff + (uint64_t)eh->e_shnum * sizeof(Elf64_Shdr) > n) return;
  const Elf64_Shdr* sh = (const Elf64_Shdr*)(b + eh->e_shoff);
  std::lock_guard<std::mutex> g(amu);
  for (int i = 0; i < eh->e_shnum; i++) {
    if (sh[i].sh_type != SHT_SYMTAB || sh[i].sh_link >= eh->e_shnum) continue;
    const Elf64_Shdr& st = sh[sh[i].sh_link];
    const Elf64_Sym* sy = (const Elf64_Sym*)(b + sh[i].sh_offset);
    size_t ns = sh[i].sh_size / sizeof(Elf64_Sym);
    for (size_t j = 0; j < ns; j++) {
      if (ELF64_ST_TYPE(sy[j].st_info) != STT_FUNC || sy[j].st_shndx == 0 || sy[j].st_shndx >= eh->e_shnum) continue;
      if (sy[j].st_name >= st.sh_size) continue;
      std::string name((const char*)b + st.sh_offset + sy[j].st_name);
      const Elf64_Shdr& tx = sh[sy[j].st_shndx];
      uint64_t off = tx.sh_offset + (sy[j].st_value - tx.sh_addr);
      bool ok = sy[j].st_value >= tx.sh_addr && off + 24 <= n && !memcmp(b + off, INV_SEQ, 24);
      if (ok) { marked.insert(name); n_marked++; } else { unmarked.insert(name); n_unmarked++; }
    }
  }
}
static inline bool is_allowed(uint64_t ko) { std::lock_guard<std::mutex> g(amu); return allowed.count(ko); }
static inline Q* find(hsa_signal_t s) {
  int n = nq.load(std::memory_order_acquire);
  for (int i = 0; i < n; i++) if (qs[i].live && qs[i].doorbell == s.handle) return &qs[i];
  return nullptr;
}
static void patch(Q* e, hsa_signal_value_t v) {
  uint64_t last = (uint64_t)v;  // doorbell value = index of the last packet written
  if (last + 1 <= e->next) return;
  uint64_t start = e->next;
  if (last + 1 - start > e->q->size) start = last + 1 - e->q->size;
  for (uint64_t i = start; i <= last; i++) {
    uint16_t* hp = (uint16_t*)((char*)e->q->base_address + (i % e->q->size) * 64);
    uint16_t h = __atomic_load_n(hp, __ATOMIC_ACQUIRE);
    int type = h & 0xFF;
    if (type == HSA_PACKET_TYPE_KERNEL_DISPATCH) {
      n_kern++;
      int acq = (h >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3;
      bool want = mode == 1 || (mode == 2 && e->prev_kernel) ||
                  (mode == 3 && is_allowed(((hsa_kernel_dispatch_packet_t*)hp)->kernel_object));
      if (want && acq == HSA_FENCE_SCOPE_AGENT) {
        h &= ~(3 << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE);
        __atomic_store_n(hp, h, __ATOMIC_RELEASE);
        n_patched++;
      }
      e->prev_kernel = 1;
    } else {
      e->prev_kernel = 0;
    }
  }
  e->next = last + 1;
}
static void store_relaxed(hsa_signal_t s, hsa_signal_value_t v) {
  if (mode > 0) if (Q* e = find(s)) { n_bells++; patch(e, v); }
  orig_core.hsa_signal_store_relaxed_fn(s, v);
}
static void store_screlease(hsa_signal_t s, hsa_signal_value_t v) {
  if (mode > 0) if (Q* e = find(s)) { n_bells++; patch(e, v); }
  orig_core.hsa_signal_store_screlease_fn(s, v);
}
static hsa_status_t queue_create(hsa_agent_t agent, uint32_t size, hsa_queue_type32_t type,
                                 void (*cb)(hsa_status_t, hsa_queue_t*, void*), void* data,
                                 uint32_t pss, uint32_t gss, hsa_queue_t** queue) {
  hsa_status_t s = orig_core.hsa_queue_create_fn(agent, size, type, cb, data, pss, gss, queue);
  if (s != HSA_STATUS_SUCCESS) return s;
  hsa_device_type_t dt; orig_core.hsa_agent_get_info_fn(agent, HSA_AGENT_INFO_DEVICE, &dt);
  if (dt == HSA_DEVICE_TYPE_GPU) {
    std::lock_guard<std::mutex> g(mu);
    int i = nq.load();
    if (i < 64) {
      qs[i] = Q{*queue, (*queue)->doorbell_signal.handle, orig_core.hsa_queue_load_write_index_relaxed_fn(*queue), 0, true};
      nq.store(i + 1, std::memory_order_release);
    }
  }
  return s;
}
static hsa_status_t queue_destroy(hsa_queue_t* q) {
  { std::lock_guard<std::mutex> g(mu); for (int i = 0; i < nq.load(); i++) if (qs[i].q == q) qs[i].live = false; }
  return orig_core.hsa_queue_destroy_fn(q);
}
static hsa_status_t reader_mem(const void* code, size_t size, hsa_code_object_reader_t* r) {
  scan_elf(code, size);
  return orig_core.hsa_code_object_reader_create_from_memory_fn(code, size, r);
}
static hsa_status_t sym_info(hsa_executable_symbol_t sym, hsa_executable_symbol_info_t attr, void* value) {
  hsa_status_t s = orig_core.hsa_executable_symbol_get_info_fn(sym, attr, value);
  if (s == HSA_STATUS_SUCCESS && attr == HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT) {
    uint32_t len = 0;
    if (orig_core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len) == HSA_STATUS_SUCCESS && len < 4096) {
      std::string name(len, '\0');
      orig_core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, &name[0]);
      if (name.size() > 3 && name.compare(name.size() - 3, 3, ".kd") == 0) name.resize(name.size() - 3);
      std::lock_guard<std::mutex> g(amu);
      if (marked.count(name) && !unmarked.count(name)) {
        if (allowed.insert(*(uint64_t*)value).second) n_allowed++;
        if (getenv("AQLP_VERBOSE") && atoi(getenv("AQLP_VERBOSE")) > 1) fprintf(stderr, "aqlpatch: allow %s\n", name.c_str());
      }
    }
  }
  return s;
}
static void report() {
  if (getenv("AQLP_VERBOSE")) fprintf(stderr, "aqlpatch: mode %d queues %d doorbells %llu kernels %llu patched %llu elf-syms marked %llu unmarked %llu allowed-objs %llu\n", mode,
      nq.load(), (unsigned long long)n_bells.load(), (unsigned long long)n_kern.load(), (unsigned long long)n_patched.load(),
      (unsigned long long)n_marked.load(), (unsigned long long)n_unmarked.load(), (unsigned long long)n_allowed.load());
}
static void segv(int sig) {
  void* bt[64]; int n = backtrace(bt, 64);
  fprintf(stderr, "aqlpatch: signal %d backtrace:\n", sig); backtrace_symbols_fd(bt, n, 2); _exit(139);
}
static bool installed = false;
static void install(HsaApiTable* table) {
  if (installed) return;
  installed = true;
  const char* m = getenv("AQLP_MODE"); if (m) mode = atoi(m);
  orig_core = *table->core_;
  table->core_->hsa_queue_create_fn = queue_create;
  table->core_->hsa_queue_destroy_fn = queue_destroy;
  table->core_->hsa_signal_store_relaxed_fn = store_relaxed;
  table->core_->hsa_signal_store_screlease_fn = store_screlease;
  table->core_->hsa_code_object_reader_create_from_memory_fn = reader_mem;
  table->core_->hsa_executable_symbol_get_info_fn = sym_info;
  atexit(report);
  if (getenv("AQLP_BT")) signal(SIGSEGV, segv);
  if (getenv("AQLP_VERBOSE")) fprintf(stderr, "aqlpatch: installed mode %d\n", mode);
}
// Legacy ROCr tools path (HSA_TOOLS_LIB); ROCr skips it when rocprofiler-register is in the process (torch).
extern "C" bool OnLoad(HsaApiTable* table, uint64_t, uint64_t, const char* const*) { install(table); return true; }
extern "C" void OnUnload() {}
// rocprofiler-sdk path (ROCP_TOOL_LIBRARIES=libaqlpatch.so).
static void on_table(rocprofiler_intercept_table_t type, uint64_t, uint64_t, void** tables, uint64_t n, void*) {
  if (type == ROCPROFILER_HSA_TABLE && n > 0) install((HsaApiTable*)tables[0]);
}
static int find_sdk(struct dl_phdr_info* info, size_t, void* out) {
  if (info->dlpi_name && strstr(info->dlpi_name, "librocprofiler-sdk.so")) { *(const char**)out = info->dlpi_name; return 1; }
  return 0;
}
extern "C" rocprofiler_tool_configure_result_t* rocprofiler_configure(uint32_t, const char*, uint32_t, rocprofiler_client_id_t* id) {
  if (id) id->name = "aqlpatch";
  const char* path = nullptr; dl_iterate_phdr(find_sdk, &path);
  void* h = path ? dlopen(path, RTLD_NOW | RTLD_NOLOAD) : nullptr;
  typedef rocprofiler_status_t (*reg_t)(rocprofiler_intercept_library_cb_t, int, void*);
  reg_t reg = h ? (reg_t)dlsym(h, "rocprofiler_at_intercept_table_registration") : nullptr;
  if (!reg) { fprintf(stderr, "aqlpatch: rocprofiler-sdk not found (%s)\n", path ? path : "-"); return nullptr; }
  rocprofiler_status_t st = reg(on_table, ROCPROFILER_HSA_TABLE, nullptr);
  if (getenv("AQLP_VERBOSE")) fprintf(stderr, "aqlpatch: rocprofiler tool registered (%s) status %d\n", path, (int)st);
  static rocprofiler_tool_configure_result_t cfg{sizeof(rocprofiler_tool_configure_result_t), nullptr, nullptr, nullptr};
  return &cfg;
}
