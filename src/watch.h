// Notes what could spoil a measurement of time: other programs, heat, swapping, the battery, the
// display, and copies of files in the page cache. Taking a note must not spoil anything itself.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rowhide {

struct Note {
  uint64_t ns;               // mach_absolute_time() in nanoseconds
  double cpu_s;              // CPU time of the whole computer since its start, all cores together
  double own_cpu_s;          // of this, by this process
  uint64_t swapped;          // pages swapped in and out, and those (de)compressed in memory
  uint64_t disk_read;        // bytes, by all programs, from the internal disk
  uint64_t disk_written;
  uint64_t own_disk_read;    // bytes, by this process
  uint64_t free_bytes;       // memory that is free, or could be at once
  int heat;                  // 0: nominal, larger: the system slows things down
  bool on_battery;
  bool display_asleep;
  bool low_power;            // the low power mode

  // When programs use the GPU at once, the system counts each moment for one of them only, mostly
  // for the one with the shorter command buffers. So beside a busy program, the time of another is
  // too low. What a program did since the last note is lost when it ends, so the notes count these
  // programs; but one that starts and ends between two notes leaves no trace.
  double gpu_s;              // GPU time of all programs since they started, also if they have ended
  double own_gpu_s;          // of this, by this process
  uint64_t gpu_ended;        // other programs that could use the GPU and ended since the first note
};

Note take_note();

struct Limits {
  double other_cores = 0.35;           // cores that other programs may keep busy, on average
  uint64_t other_disk_per_s = 50e6;    // bytes per second that others may read and write
  uint64_t swapped_per_s = 200;        // pages per second
  // Seconds of the GPU per second that others may use. With the display on and nobody at the
  // computer, it was 0.001 in the median of 10 s, and at most 0.045, around a full minute.
  double other_gpu = 0.05;
};

// What went wrong between two notes, each as a short text; empty if the time is good.
std::vector<std::string> problems(const Note &before, const Note &after, const Limits &limits);

// The share of a part of a file that the page cache holds, from 0 to 1. Looking does not load it.
double cached_share(const std::string &path, uint64_t offset, uint64_t bytes);

// Drops the file from the page cache, without root. Returns the share that is left.
double drop_from_cache(const std::string &path);

std::string as_json(const Note &note);  // one line

}  // namespace rowhide
