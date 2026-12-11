// Long-lived RKNN inference worker for the CCTV service.
//
// Protocol (binary, one frame in / one result out, both blocking):
//   stdin       : 640*640*3 bytes RGB (letterboxed by the caller)
//   result pipe : int32 n, then n*4 float32 boxes (cx,cy,w,h normalized),
//                 then n*10 float32 class scores (already sigmoided)
//   n = -1 marks an inference failure for that frame.
//
// The RKNN runtime prints to stdout during init, so stdout is redirected to
// /dev/null right after startup and the binary channel uses a dup of the
// original fd. That keeps the pipe clean without depending on log levels.
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "split_detector.h"

static const char* kDefaultPrefix =
    "/home/radxa/rknn/models/rtdetr_dystar_backbone_neck_mixed_npu.rknn";
static const char* kDefaultDecoder =
    "/home/radxa/zepher-build/decoder_fp16.rknn";

int main(int argc, char** argv) {
    const char* prefix = argc > 1 ? argv[1] : kDefaultPrefix;
    const char* decoder = argc > 2 ? argv[2] : kDefaultDecoder;

    // keep a private copy of stdout for the binary channel, silence the rest
    int data_fd = dup(STDOUT_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (data_fd < 0 || devnull < 0) return 1;
    dup2(devnull, STDOUT_FILENO);
    close(devnull);
    FILE* out = fdopen(data_fd, "wb");
    if (!out) return 1;

    SplitDetector det;
    if (!det.init(prefix, decoder, RKNN_NPU_CORE_0)) {
        fprintf(stderr, "init failed\n");
        return 1;
    }
    fprintf(stderr, "READY\n");
    fflush(stderr);

    const int N = INPUT_W * INPUT_H * 3;
    std::vector<unsigned char> frame((size_t)N);

    while (true) {
        size_t got = fread(frame.data(), 1, (size_t)N, stdin);
        if (got != (size_t)N) break;

        unsigned char* heap = static_cast<unsigned char*>(malloc((size_t)N));
        if (!heap) break;
        memcpy(heap, frame.data(), (size_t)N);

        auto dma = std::make_shared<DmaBuffer>();
        dma->heap = true;
        dma->ptr = heap;
        dma->size = (size_t)N;
        dma->width = INPUT_W;
        dma->height = INPUT_H;

        FrameBundle fb;
        if (!det.infer(dma, fb)) {
            int bad = -1;
            fwrite(&bad, sizeof(int), 1, out);
            fflush(out);
            continue;
        }

        int cnt = fb.num_boxes;
        fwrite(&cnt, sizeof(int), 1, out);
        if (cnt > 0) {
            fwrite(fb.pred_boxes.data(), sizeof(float), (size_t)cnt * 4, out);
            fwrite(fb.pred_logits.data(), sizeof(float),
                   (size_t)cnt * NUM_CLASSES, out);
        }
        fflush(out);
    }
    return 0;
}
