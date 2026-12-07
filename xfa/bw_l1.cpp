// L1 -> GRF load bandwidth: N independent loads of BYTES each per iteration from a small resident buffer (fits L1), XOR-accumulated.
// usage: bw_l1 BYTES N THREADS_PER_EU OFFSET_BYTES [dpas]   (GRF mode via -DGRFP). 'dpas' (512B only) issues one dpas per load to test load/DPAS overlap.
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace sycl; using namespace sycl::ext::intel::esimd; namespace xmx = sycl::ext::intel::esimd::xmx; using PT = xmx::dpas_argument_type;
template <int BYTES, int N, bool DP>
void run(queue &q, const int32_t *buf, int32_t *out, size_t threads, int iters, int off_dw, double &sec) {
  constexpr int DW = BYTES / 4;
  auto e = q.submit([&](handler &h) {
    sycl::ext::oneapi::experimental::properties pp{sycl::ext::intel::experimental::grf_size<GRFP>};
    h.parallel_for(range<1>(threads), pp, [=](id<1> id) SYCL_ESIMD_KERNEL {
      const uint32_t t = id[0];
      simd<int32_t, DW> acc(0); simd<float, 128> d(0.f); simd<int32_t, 64> a(t);
      for (int i = 0; i < iters; i++) {
#pragma unroll
        for (int u = 0; u < N; u++) {
          const uint32_t o = ((uint32_t(i * N + u) * 7 + t) & 63) * 128 + off_dw;
          simd<int32_t, DW> v = block_load<int32_t, DW>(buf + o);
          if constexpr (DP && DW >= 128) d = xmx::dpas<8, 8, float, float, int32_t, int32_t, PT::bf16, PT::bf16>(d, v, a);
          else acc ^= v;
        }
      }
      if constexpr (DP) { simd<int32_t, 128> r = d.template bit_cast_view<int32_t>(); r.copy_to(out + t * 128); }
      else { acc.copy_to(out + size_t(t) * DW); }
    });
  });
  e.wait(); sec = double(e.template get_profiling_info<sycl::info::event_profiling::command_end>() - e.template get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-9;
}
template <int B> void dispatch(queue &q, const int32_t *buf, int32_t *out, size_t th, int iters, int N, int off, bool dp, double &s) {
  if (dp) { if (N == 8) run<B, 8, true>(q, buf, out, th, iters, off, s); else run<B, 16, true>(q, buf, out, th, iters, off, s); }
  else { if (N == 8) run<B, 8, false>(q, buf, out, th, iters, off, s); else run<B, 16, false>(q, buf, out, th, iters, off, s); }
}
int main(int argc, char **argv) {
  int bytes = atoi(argv[1]), N = atoi(argv[2]), tpe = atoi(argv[3]), off = atoi(argv[4]) / 4; bool dp = argc > 5;
  queue q{property::queue::enable_profiling{}};
  int32_t *buf = malloc_device<int32_t>(64 * 128 + 4096, q); std::vector<int32_t> h(64 * 128 + 4096, 1); q.memcpy(buf, h.data(), h.size() * 4).wait();
  size_t threads = size_t(160) * tpe;
  int32_t *out = malloc_device<int32_t>(threads * 512 + 4096, q);
  int iters = 20000 / N; double best = 1e9;
  for (int r = 0; r < 4; r++) { double s = 0;
    if (bytes == 64) dispatch<64>(q, buf, out, threads, iters, N, off, dp, s); else if (bytes == 128) dispatch<128>(q, buf, out, threads, iters, N, off, dp, s);
    else if (bytes == 256) dispatch<256>(q, buf, out, threads, iters, N, off, dp, s); else dispatch<512>(q, buf, out, threads, iters, N, off, dp, s);
    if (s < best) best = s; }
  double tot = double(threads) * iters * N * bytes;
  printf("bytes=%3d N=%2d thr/EU=%d off=%3dB %-6s: %.2f TB/s (%.0f B/clk/core @2.4GHz) %.2f Gmsg/s\n", bytes, N, tpe, off * 4, dp ? "+dpas" : "", tot / best * 1e-12, tot / best / 20 / 2.4e9, double(threads) * iters * N / best * 1e-9);
}
