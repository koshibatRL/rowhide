#include "gpu.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <utility>

extern const char kKernels[];

namespace rowhide {
namespace {

[[noreturn]] void fail(const std::string &what, NSError *error) {
  throw std::runtime_error(what + (error ? std::string(": ") + error.description.UTF8String : ""));
}

constexpr size_t kKept = 64;  // command buffers whose times can still be asked for

// Memory from the system, for more than one buffer
struct Region {
  char *data;
  size_t bytes;

  explicit Region(size_t size) : bytes(size) {
    void *const place = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (place == MAP_FAILED) throw std::runtime_error("no memory for " + std::to_string(bytes) + " bytes");
    data = static_cast<char *>(place);
  }
  Region(Region &&other) noexcept : data(other.data), bytes(std::exchange(other.bytes, 0)) {}
  Region(const Region &) = delete;
  ~Region() { if (bytes > 0) munmap(data, bytes); }
};

// One allocate(). The second buffer sees the end of the same memory.
struct Buffers {
  id<MTLBuffer> first, second;
  size_t second_begins;
};

}  // namespace

struct Gpu::Inside {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  std::vector<id<MTLLibrary>> libraries;
  // Metal does not watch our memory, so it may start a command buffer before the last one has
  // finished. The fence stops it.
  id<MTLFence> fence;
  id<MTLSharedEvent> done;  // the number of the last steps that the GPU has finished
  std::vector<Region> regions;  // must outlive their buffers
  std::vector<Buffers> memories;
  std::vector<id<MTLComputePipelineState>> kernels;
  std::map<std::string, Kernel> known;
  std::deque<id<MTLCommandBuffer>> sent;
  uint64_t count = 0;
  uint64_t checked = 0;  // so many have not failed

  // For keep_awake: a queue of its own, so that the real steps need not wait for these, and two
  // command buffers in turn, so that one follows the other without a gap.
  id<MTLCommandQueue> idle_queue;
  id<MTLBuffer> idle_result;
  Kernel idle;
  std::array<id<MTLCommandBuffer>, 2> idling = {nil, nil};
  size_t turn = 0;

  // Null for those that are forgotten; the GPU has finished these.
  id<MTLCommandBuffer> find(uint64_t number) const {
    if (number == 0 || number > count) throw std::runtime_error("the GPU never got this number");
    if (count - number >= sent.size()) return nil;
    return sent[sent.size() - 1 - (count - number)];
  }

  // Throws if one up to this number has failed. The GPU tells it a little after the end of the
  // steps, so those that have not told it yet are checked the next time, unless we wait for it.
  void check(uint64_t number, bool wait) {
    for (; checked < number; checked++) {
      id<MTLCommandBuffer> commands = find(checked + 1);
      if (wait) [commands waitUntilCompleted];
      if (commands.status == MTLCommandBufferStatusError) fail("the GPU failed", commands.error);
      if (commands.status != MTLCommandBufferStatusCompleted) return;
    }
  }
};

std::string source_of_kernels() {
  const char *const path = std::getenv("ROWHIDE_KERNELS");  // for tests that break something
  if (!path) return kKernels;
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

Gpu::Gpu() : inside_(std::make_unique<Inside>()) {
  Inside &in = *inside_;
  @autoreleasepool {
    in.device = MTLCreateSystemDefaultDevice();
    if (in.device == nil) throw std::runtime_error("no GPU");
    in.queue = [in.device newCommandQueue];
    in.fence = [in.device newFence];
    in.done = [in.device newSharedEvent];
    add_library(source_of_kernels());
    in.idle_queue = [in.device newCommandQueue];
    in.idle_result = [in.device newBufferWithLength:sizeof(uint32_t)
                                            options:MTLResourceStorageModePrivate];
  }
  in.idle = kernel("turn_over", {});
}

Gpu::~Gpu() {
  if (inside_->count > 0) [inside_->sent.back() waitUntilCompleted];
}

int Gpu::add_library(const std::string &source) {
  Inside &in = *inside_;
  @autoreleasepool {
    NSError *error = nil;
    id<MTLLibrary> library = [in.device newLibraryWithSource:@(source.c_str())
                                                     options:[MTLCompileOptions new]
                                                       error:&error];
    if (library == nil) fail("cannot compile the kernels", error);
    in.libraries.push_back(library);
    return static_cast<int>(in.libraries.size()) - 1;
  }
}

Memory Gpu::allocate(size_t bytes, size_t longest, size_t written) {
  Inside &in = *inside_;
  @autoreleasepool {
    // We order the steps ourselves. No residency set: with one on the queue and more than about
    // 5 GB in it, the driver needed up to 0.3 ms more before each command buffer could start.
    const MTLResourceOptions how =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    const auto id_of_next = static_cast<int>(in.memories.size());
    const std::string none = "no memory for " + std::to_string(bytes) + " bytes";
    // If it is too much for one buffer, two of them see the same memory. They overlap, so that
    // whatever a kernel needs from a place lies in one of them.
    const size_t page = NSPageSize(), all = (bytes + page - 1) / page * page;
    size_t most = in.device.maxBufferLength;
    if (const char *const part = std::getenv("ROWHIDE_BUFFER")) {  // for tests with small models
      most = static_cast<size_t>(std::strtod(part, nullptr) * static_cast<double>(all));
    }
    const size_t first = most / page * page, both = (longest + page - 1) / page * page;
    const size_t second = first > both ? std::min(first - both, written / page * page) : 0;
    if (bytes <= most || longest == 0 || second == 0 || all - second > first) {
      id<MTLBuffer> buffer = [in.device newBufferWithLength:bytes options:how];
      if (buffer == nil) throw std::runtime_error(none);
      in.memories.push_back({buffer, nil, SIZE_MAX});
      return {static_cast<char *>(buffer.contents), bytes, id_of_next};
    }
    char *const data = in.regions.emplace_back(all).data;
    in.memories.push_back(
        {[in.device newBufferWithBytesNoCopy:data length:first options:how deallocator:nil],
         [in.device newBufferWithBytesNoCopy:data + second length:all - second options:how deallocator:nil],
         second});
    if (in.memories.back().first == nil || in.memories.back().second == nil) throw std::runtime_error(none);
    return {data, bytes, id_of_next, second};
  }
}

size_t Gpu::most_memory() const {
  return inside_->device.recommendedMaxWorkingSetSize;
}

Kernel Gpu::kernel(const std::string &name, const std::vector<Constant> &constants, int library) {
  Inside &in = *inside_;
  std::string key = std::to_string(library) + ' ' + name;
  @autoreleasepool {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    for (const Constant &constant : constants) {
      const auto number = static_cast<NSUInteger>(constant.number);
      key += ' ' + std::to_string(constant.number) + '=';
      std::visit(
          [&](auto value) {
            using T = decltype(value);
            const MTLDataType type = std::is_same_v<T, bool>      ? MTLDataTypeBool
                                     : std::is_same_v<T, int16_t> ? MTLDataTypeShort
                                                                  : MTLDataTypeInt;
            [values setConstantValue:&value type:type atIndex:number];
            key += std::to_string(value);
          },
          constant.value);
    }
    if (const auto found = in.known.find(key); found != in.known.end()) return found->second;
    NSError *error = nil;
    id<MTLFunction> function = [in.libraries.at(static_cast<size_t>(library))
        newFunctionWithName:@(name.c_str())
             constantValues:values
                      error:&error];
    if (function == nil) fail("no kernel " + name, error);
    // With MTL_SHADER_VALIDATION=1, Metal checks every access, but allows fewer threads by default.
    MTLComputePipelineDescriptor *how = [MTLComputePipelineDescriptor new];
    how.computeFunction = function;
    id<MTLComputePipelineState> made = nil;
    for (NSUInteger threads = std::getenv("MTL_SHADER_VALIDATION") ? 1024 : 0; made == nil;) {
      how.maxTotalThreadsPerThreadgroup = threads;
      made = [in.device newComputePipelineStateWithDescriptor:how
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil
                                                        error:&error];
      if (threads == 0) break;
      threads = threads > 32 ? threads / 2 : 0;
    }
    if (made == nil) fail("cannot make the kernel " + name, error);
    in.kernels.push_back(made);
    return in.known[key] = {static_cast<int>(in.kernels.size()) - 1,
                            static_cast<int>(made.maxTotalThreadsPerThreadgroup)};
  }
}

uint64_t Gpu::submit(std::span<const Step> steps) {
  Inside &in = *inside_;
  @autoreleasepool {
    id<MTLCommandBuffer> commands = [in.queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> encoder =
        [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder waitForFence:in.fence];
    int kernel = -1;
    for (const Step &step : steps) {
      // the GPU does nothing at all, and says nothing, if a threadgroup has too many threads
      if (static_cast<int>(step.threads) > step.kernel.most_threads) {
        [encoder endEncoding];
        throw std::runtime_error("too many threads in a threadgroup");
      }
      if (step.waits) [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      if (step.kernel.id != kernel) {
        kernel = step.kernel.id;
        [encoder setComputePipelineState:in.kernels[static_cast<size_t>(kernel)]];
      }
      [encoder setBytes:step.numbers length:step.numbers_bytes atIndex:0];
      for (uint32_t i = 0; i < step.n_places; i++) {
        const Place &place = step.places[i];
        const Buffers &from = in.memories[static_cast<size_t>(place.memory)];
        const bool second = place.offset >= from.second_begins;
        [encoder setBuffer:second ? from.second : from.first
                    offset:second ? place.offset - from.second_begins : place.offset
                   atIndex:i + 1];
      }
      if (step.group_memory > 0) {
        [encoder setThreadgroupMemoryLength:(step.group_memory + 15) / 16 * 16 atIndex:0];
      }
      [encoder dispatchThreadgroups:MTLSizeMake(step.groups_x, step.groups_y, 1)
              threadsPerThreadgroup:MTLSizeMake(step.threads, 1, 1)];
    }
    [encoder updateFence:in.fence];
    [encoder endEncoding];
    [commands encodeSignalEvent:in.done value:in.count + 1];
    [commands commit];
    in.sent.push_back(commands);
    in.count++;
    if (in.sent.size() > kKept) {
      in.check(in.count - kKept, true);
      in.sent.pop_front();
    }
  }
  return in.count;
}

void Gpu::wait(uint64_t number) {
  id<MTLCommandBuffer> commands = inside_->find(number);
  if (commands == nil) return;
  while (inside_->done.signaledValue < number) {  // changes earlier than the status
    if (commands.status == MTLCommandBufferStatusError) break;
    __asm__ volatile("wfe");  // rest until the next event, about a microsecond
  }
  inside_->check(number, false);
}

bool Gpu::done(uint64_t number) const {
  id<MTLCommandBuffer> commands = inside_->find(number);
  return commands == nil || inside_->done.signaledValue >= number ||
         commands.status == MTLCommandBufferStatusError;
}

void Gpu::keep_awake() {
  constexpr int32_t kTurns = 5000;
  Inside &in = *inside_;
  @autoreleasepool {
    id<MTLCommandBuffer> before = in.idling[in.turn];
    if (before != nil && before.status < MTLCommandBufferStatusCompleted) {
      __asm__ volatile("wfe");
      return;
    }
    id<MTLCommandBuffer> commands = [in.idle_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:in.kernels[static_cast<size_t>(in.idle.id)]];
    [encoder setBytes:&kTurns length:sizeof(kTurns) atIndex:0];
    [encoder setBuffer:in.idle_result offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    in.idling[in.turn] = commands;
    in.turn = 1 - in.turn;
  }
}

void Gpu::finish() { inside_->check(inside_->count, true); }

double Gpu::seconds(uint64_t number) const {
  id<MTLCommandBuffer> commands = inside_->find(number);
  if (commands == nil) throw std::runtime_error("the time of this token is forgotten");
  [commands waitUntilCompleted];
  return commands.GPUEndTime - commands.GPUStartTime;
}

}  // namespace rowhide
