// qe_create of a built Mistral 5 library without a card: dlopen the library and call qe_create as the server does, with CUDA_VISIBLE_DEVICES
// empty (tests/mistral5_qe_create.sh). What it answers goes to stderr; the exit code says whether the call returned NULL, as every build has
// to without a card. Build: cc -O2 tests/mistral5_qe_create.c -ldl -o /tmp/qe_create
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s library model_dir devices\n", argv[0]); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 2; }
    void* (*create)(const char*, const char*, int, const char*) = (void* (*)(const char*, const char*, int, const char*))dlsym(h, "qe_create");
    if (!create) { fprintf(stderr, "dlsym qe_create: %s\n", dlerror()); return 2; }
    fprintf(stderr, "qe_create(model=\"%s\", devices=\"%s\", max_t=4096, split=NULL)\n", argv[2], argv[3]);
    void* e = create(argv[2], argv[3], 4096, NULL);
    fprintf(stderr, "qe_create returned %s\n", e ? "an engine" : "NULL");
    return e ? 1 : 0;
}
