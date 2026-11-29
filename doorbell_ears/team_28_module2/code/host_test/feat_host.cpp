// feat_host.cpp -- run a board features.h on the laptop, fed exactly like the sketch feeds it.
//
// Build (pick which features.h with -I):
//   clang++ -O2 -std=c++17 -I ../doorbell_board_starter feat_host.cpp -o feat_starter
//   clang++ -O2 -std=c++17 -I ../doorbell_board         feat_host.cpp -o feat_fast
// Run:
//   ./feat_fast samples.f32 out.f32 fs win hop nfft mels mfcc
// samples.f32 = the DEQUANTISED float32 samples the board would see (little-endian).
// out.f32     = frames x outSize float32. Prints the average microseconds per frame (laptop CPU!).
#include <chrono>
#include <cstdio>
#include <vector>
#include "features.h"

int main(int argc, char **argv) {
  if (argc != 9) { fprintf(stderr, "usage: in.f32 out.f32 fs win hop nfft mels mfcc\n"); return 1; }
  FeatCfg c;
  c.fs = atoi(argv[3]); c.win = atoi(argv[4]); c.hop = atoi(argv[5]);
  c.nfft = atoi(argv[6]); c.mels = atoi(argv[7]); c.mfcc = atoi(argv[8]);
  FILE *fi = fopen(argv[1], "rb"); if (!fi) { perror("in"); return 1; }
  std::vector<float> x; float v;
  while (fread(&v, 4, 1, fi) == 1) x.push_back(v);
  fclose(fi);
  FeaturePipeline feat;
  if (!feat.begin(c)) { fprintf(stderr, "bad config\n"); return 1; }
  std::vector<float> fbuf(c.win), out(feat.outSize());
  FILE *fo = fopen(argv[2], "wb");
  int fcount = 0, frames = 0; double total_us = 0;
  for (size_t i = 0; i < x.size(); i++) {           // same sliding buffer as pushSamples()
    fbuf[fcount++] = x[i];
    if (fcount == c.win) {
      auto t = std::chrono::high_resolution_clock::now();
      feat.compute(fbuf.data(), out.data());
      total_us += std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t).count();
      fwrite(out.data(), 4, out.size(), fo); frames++;
      memmove(fbuf.data(), fbuf.data() + c.hop, sizeof(float) * (c.win - c.hop));
      fcount -= c.hop;
    }
  }
  fclose(fo);
  printf("frames=%d avg_us=%.2f\n", frames, frames ? total_us / frames : 0.0);
  return 0;
}
