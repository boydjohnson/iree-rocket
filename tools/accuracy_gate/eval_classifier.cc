// Copyright 2026 The iree-rocket Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Runs a single-input classifier over a file of preprocessed images, loading
// the module once: the board half of tools/accuracy_gate.py.
//
//   eval_classifier [--cpu-only] [--cpu-ids=4-7] [--start=K] [--count=N]
//       MODULE.vmfb FUNCTION IMAGES.f32 DIMS LOGITS.f32 [TIMES.u64]
//
// IMAGES.f32 is a headerless stack of f32 tensors of shape DIMS (e.g.
// 1x3x224x224), already preprocessed exactly as the host arms see them. Each
// image's first output is appended to LOGITS.f32 as raw f32, and, if given,
// its invoke wall time in nanoseconds to TIMES.u64. Both are flushed after
// every image, so a run that dies leaves a valid prefix; --start resumes it
// (the files are opened for append when --start > 0).
//
// It stops at the first non-OK status and names the image index: a failed NPU
// job can wedge every later job on that core, and a run that kept going would
// score those as misclassifications instead of failing.
//
// Everything that decides accuracy lives on the host; this only turns tensors
// into logits, and scoring a prefix of the file is always valid.

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rocket/runtime.h"

namespace {

void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [--cpu-only] [--cpu-ids=LIST] [--start=K] "
               "[--count=N]\n"
               "    MODULE.vmfb FUNCTION IMAGES.f32 DIMS LOGITS.f32 "
               "[TIMES.u64]\n"
               "  DIMS is the per-image input shape, e.g. 1x3x224x224\n",
               argv0);
}

bool parse_dims(const char* text, std::vector<iree_hal_dim_t>* dims) {
  dims->clear();
  const char* p = text;
  while (*p) {
    char* end = nullptr;
    unsigned long long value = std::strtoull(p, &end, 10);
    if (end == p || value == 0) return false;
    dims->push_back(static_cast<iree_hal_dim_t>(value));
    if (*end == 'x') {
      p = end + 1;
    } else if (*end == '\0') {
      p = end;
    } else {
      return false;
    }
  }
  return !dims->empty();
}

struct Mapping {
  void* data = MAP_FAILED;
  size_t size = 0;
  ~Mapping() {
    if (data != MAP_FAILED) munmap(data, size);
  }
};

iree_status_t map_file(const char* path, Mapping* out) {
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    return iree_make_status(IREE_STATUS_NOT_FOUND, "cannot open %s: %s", path,
                            std::strerror(errno));
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size == 0) {
    close(fd);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "%s is empty", path);
  }
  out->size = static_cast<size_t>(st.st_size);
  out->data = mmap(nullptr, out->size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (out->data == MAP_FAILED) {
    return iree_make_status(IREE_STATUS_INTERNAL, "mmap %s: %s", path,
                            std::strerror(errno));
  }
  return iree_ok_status();
}

struct Args {
  bool cpu_only = false;
  std::string cpu_ids;
  long start = 0;
  long count = -1;
  const char* module = nullptr;
  const char* function = nullptr;
  const char* images = nullptr;
  const char* dims = nullptr;
  const char* logits = nullptr;
  const char* times = nullptr;
};

bool parse_args(int argc, char** argv, Args* args) {
  std::vector<const char*> positional;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "--cpu-only") == 0) {
      args->cpu_only = true;
    } else if (std::strncmp(a, "--cpu-ids=", 10) == 0) {
      args->cpu_ids = a + 10;
    } else if (std::strncmp(a, "--start=", 8) == 0) {
      args->start = std::strtol(a + 8, nullptr, 10);
    } else if (std::strncmp(a, "--count=", 8) == 0) {
      args->count = std::strtol(a + 8, nullptr, 10);
    } else if (a[0] == '-' && a[1] == '-') {
      std::fprintf(stderr, "unknown flag %s\n", a);
      return false;
    } else {
      positional.push_back(a);
    }
  }
  if (positional.size() != 5 && positional.size() != 6) return false;
  args->module = positional[0];
  args->function = positional[1];
  args->images = positional[2];
  args->dims = positional[3];
  args->logits = positional[4];
  if (positional.size() == 6) args->times = positional[5];
  return args->start >= 0;
}

iree_status_t run(const Args& args) {
  std::vector<iree_hal_dim_t> dims;
  if (!parse_dims(args.dims, &dims)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "bad DIMS '%s'",
                            args.dims);
  }
  size_t image_elements = 1;
  for (iree_hal_dim_t d : dims) image_elements *= static_cast<size_t>(d);
  const size_t image_bytes = image_elements * sizeof(float);

  Mapping images;
  IREE_RETURN_IF_ERROR(map_file(args.images, &images));
  if (images.size % image_bytes != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "%s is %zu bytes, not a whole number of %zu-byte "
                            "images",
                            args.images, images.size, image_bytes);
  }
  const long total = static_cast<long>(images.size / image_bytes);
  long end = args.count < 0 ? total : args.start + args.count;
  if (end > total) end = total;
  if (args.start >= end) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "--start=%ld leaves nothing of %ld image(s)",
                            args.start, total);
  }

  iree_allocator_t host = iree_allocator_system();
  iree_runtime_instance_options_t instance_options;
  iree_runtime_instance_options_initialize(&instance_options);
  iree_runtime_instance_options_use_all_available_drivers(&instance_options);
  iree_runtime_instance_t* instance = nullptr;
  IREE_RETURN_IF_ERROR(
      iree_runtime_instance_create(&instance_options, host, &instance));

  rocket_runtime_session_options_t options;
  rocket_runtime_session_options_initialize(&options);
  if (args.cpu_only) options.devices = ROCKET_RUNTIME_DEVICES_CPU_ONLY;
  if (!args.cpu_ids.empty()) {
    options.cpu_policy = ROCKET_RUNTIME_CPU_POLICY_LIST;
    options.cpu_ids = args.cpu_ids.c_str();
  }

  rocket_runtime_session_t* session = nullptr;
  rocket_runtime_call_t call = {};
  FILE* logits_file = nullptr;
  FILE* times_file = nullptr;
  std::vector<uint8_t> output_bytes;
  long done = 0;

  iree_status_t status =
      rocket_runtime_session_create(instance, &options, host, &session);
  if (iree_status_is_ok(status)) {
    status = rocket_runtime_session_append_bytecode_module_from_file(
        session, args.module);
  }
  if (iree_status_is_ok(status)) {
    status = rocket_runtime_call_initialize_by_name(
        session, iree_make_cstring_view(args.function), &call);
  }
  if (iree_status_is_ok(status)) {
    const char* mode = args.start > 0 ? "ab" : "wb";
    logits_file = std::fopen(args.logits, mode);
    if (args.times) times_file = std::fopen(args.times, mode);
    if (!logits_file || (args.times && !times_file)) {
      status = iree_make_status(IREE_STATUS_PERMISSION_DENIED,
                                "cannot open the output file(s)");
    }
  }

  iree_hal_device_t* device =
      session ? rocket_runtime_session_device(session, 0) : nullptr;
  iree_hal_buffer_params_t params = {};
  params.type = IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL;
  params.usage = IREE_HAL_BUFFER_USAGE_DEFAULT;

  for (long i = args.start; iree_status_is_ok(status) && i < end; ++i) {
    const uint8_t* src =
        static_cast<const uint8_t*>(images.data) + static_cast<size_t>(i) *
                                                       image_bytes;
    iree_hal_buffer_view_t* input = nullptr;
    iree_hal_buffer_view_t* output = nullptr;
    status = iree_hal_buffer_view_allocate_buffer_copy(
        device, rocket_runtime_session_device_allocator(session), dims.size(),
        dims.data(), IREE_HAL_ELEMENT_TYPE_FLOAT_32,
        IREE_HAL_ENCODING_TYPE_DENSE_ROW_MAJOR, params,
        iree_make_const_byte_span(src, image_bytes), &input);
    auto t0 = std::chrono::steady_clock::now();
    if (iree_status_is_ok(status)) {
      status = rocket_runtime_call_inputs_push_back_buffer_view(&call, input);
    }
    if (iree_status_is_ok(status)) {
      status = rocket_runtime_call_invoke(&call, /*flags=*/0);
    }
    if (iree_status_is_ok(status)) {
      status = rocket_runtime_call_outputs_pop_front_buffer_view(&call, &output);
    }
    auto t1 = std::chrono::steady_clock::now();
    if (iree_status_is_ok(status)) {
      if (iree_hal_buffer_view_element_type(output) !=
          IREE_HAL_ELEMENT_TYPE_FLOAT_32) {
        status = iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                  "output 0 is not f32");
      }
    }
    if (iree_status_is_ok(status)) {
      iree_device_size_t length = iree_hal_buffer_view_byte_length(output);
      if (output_bytes.empty()) {
        output_bytes.resize(static_cast<size_t>(length));
      } else if (output_bytes.size() != length) {
        status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                                  "output size changed at image %ld", i);
      }
      if (iree_status_is_ok(status)) {
        status = iree_hal_device_transfer_d2h(
            device, iree_hal_buffer_view_buffer(output), 0,
            output_bytes.data(), length, IREE_HAL_TRANSFER_BUFFER_FLAG_DEFAULT,
            iree_infinite_timeout());
      }
    }
    if (iree_status_is_ok(status)) {
      uint64_t ns = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0)
              .count());
      if (std::fwrite(output_bytes.data(), 1, output_bytes.size(),
                      logits_file) != output_bytes.size() ||
          std::fflush(logits_file) != 0 ||
          (times_file && (std::fwrite(&ns, sizeof(ns), 1, times_file) != 1 ||
                          std::fflush(times_file) != 0))) {
        status = iree_make_status(IREE_STATUS_DATA_LOSS, "short write");
      }
    }
    iree_hal_buffer_view_release(output);
    iree_hal_buffer_view_release(input);
    rocket_runtime_call_reset(&call);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(status, "at image %ld", i);
      break;
    }
    ++done;
    if (done % 500 == 0) {
      std::fprintf(stderr, "%ld/%ld\n", i + 1, end);
    }
  }

  std::fprintf(stderr, "ran %ld image(s) [%ld, %ld) of %ld, %zu output bytes each\n",
               done, args.start, args.start + done, total, output_bytes.size());
  if (times_file) std::fclose(times_file);
  if (logits_file) std::fclose(logits_file);
  if (call.session) rocket_runtime_call_deinitialize(&call);
  rocket_runtime_session_release(session);
  iree_runtime_instance_release(instance);
  return status;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!parse_args(argc, argv, &args)) {
    usage(argv[0]);
    return 2;
  }
  iree_status_t status = run(args);
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return 1;
  }
  return 0;
}
