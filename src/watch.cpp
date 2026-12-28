#include "watch.h"

#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/ps/IOPSKeys.h>
#include <IOKit/ps/IOPowerSources.h>
#include <IOKit/storage/IOBlockStorageDriver.h>
#include <IOKit/storage/IOStorageProtocolCharacteristics.h>
#include <fcntl.h>
#include <libkern/OSThermalNotification.h>
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <notify.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace rowhide {
namespace {

// What stands for a value that the system did not tell. problems() reports each of them.
constexpr uint64_t kUnknown = std::numeric_limits<uint64_t>::max();
constexpr double kUnknownTime = std::numeric_limits<double>::quiet_NaN();
constexpr int kUnknownHeat = -1;

constexpr int64_t kUnsurePages = 50;  // so many decompressions may be missing in a note
constexpr uint64_t kAtOnce = 1'000'000;  // ns within which clock and counters must be read

// Where the values come from. To find these takes longer than to ask them.
struct Sources {
  mach_timebase_info_data_t clock{};
  host_t host = mach_host_self();
  std::vector<io_service_t> disks;  // the internal ones
  io_service_t gpu = IO_OBJECT_NULL;
  id process = nullptr;  // the NSProcessInfo
  SEL low_power = sel_registerName("isLowPowerModeEnabled");
};

bool is_text(CFTypeRef value, CFStringRef text) { return value != nullptr && CFEqual(value, text); }

// False if these facts do not tell the number.
bool get_number(CFTypeRef facts, CFStringRef key, int64_t *number) {
  if (facts == nullptr || CFGetTypeID(facts) != CFDictionaryGetTypeID()) return false;
  const void *value = CFDictionaryGetValue(static_cast<CFDictionaryRef>(facts), key);
  return value != nullptr && CFGetTypeID(value) == CFNumberGetTypeID() &&
         CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberSInt64Type, number);
}

// The slot for SD cards counts as internal too, but no model is read from there.
bool is_internal(io_service_t disk) {
  const CFTypeRef about = IORegistryEntrySearchCFProperty(
      disk, kIOServicePlane, CFSTR(kIOPropertyProtocolCharacteristicsKey), kCFAllocatorDefault,
      kIORegistryIterateRecursively | kIORegistryIterateParents);
  if (about == nullptr) return false;
  bool internal = false;
  if (CFGetTypeID(about) == CFDictionaryGetTypeID()) {
    const auto facts = static_cast<CFDictionaryRef>(about);
    const auto fact = [&](CFStringRef key) { return CFDictionaryGetValue(facts, key); };
    internal = is_text(fact(CFSTR(kIOPropertyPhysicalInterconnectLocationKey)),
                       CFSTR(kIOPropertyInternalKey)) &&
               !is_text(fact(CFSTR(kIOPropertyPhysicalInterconnectTypeKey)),
                        CFSTR(kIOPropertyPhysicalInterconnectTypeSecureDigital));
  }
  CFRelease(about);
  return internal;
}

Sources find_sources() {
  Sources all;
  mach_timebase_info(&all.clock);
  io_iterator_t drivers = IO_OBJECT_NULL;
  if (IOServiceGetMatchingServices(kIOMainPortDefault,
                                   IOServiceMatching(kIOBlockStorageDriverClass), &drivers) ==
      KERN_SUCCESS) {
    while (const io_service_t disk = IOIteratorNext(drivers)) {
      if (is_internal(disk)) {
        all.disks.push_back(disk);
      } else {
        IOObjectRelease(disk);
      }
    }
    IOObjectRelease(drivers);
  }
  all.gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
  const Class about = objc_getClass("NSProcessInfo");
  if (about != nullptr && class_respondsToSelector(about, all.low_power)) {
    all.process = reinterpret_cast<id (*)(Class, SEL)>(objc_msgSend)(
        about, sel_registerName("processInfo"));
  }
  return all;
}

const Sources &sources() {
  static const Sources all = find_sources();
  return all;
}

uint64_t to_ns(uint64_t ticks) { return ticks * sources().clock.numer / sources().clock.denom; }

// The CPU time of all cores, in steps of 10 ms for each core and kind of work.
double cpu_time() {
  natural_t cores = 0;
  processor_info_array_t list = nullptr;
  mach_msg_type_number_t count = 0;
  if (host_processor_info(sources().host, PROCESSOR_CPU_LOAD_INFO, &cores, &list, &count) !=
      KERN_SUCCESS) {
    return kUnknownTime;
  }
  const auto *load = reinterpret_cast<const processor_cpu_load_info *>(list);
  uint64_t ticks = 0;
  for (natural_t i = 0; i < cores; i++) {
    for (const int kind : {CPU_STATE_USER, CPU_STATE_SYSTEM, CPU_STATE_NICE}) {
      ticks += load[i].cpu_ticks[kind];
    }
  }
  vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(list), count * sizeof(integer_t));
  return static_cast<double>(ticks) / static_cast<double>(sysconf(_SC_CLK_TCK));
}

void ask_disks(Note *note) {
  note->disk_read = note->disk_written = sources().disks.empty() ? kUnknown : 0;
  for (const io_service_t disk : sources().disks) {
    const CFTypeRef statistics = IORegistryEntryCreateCFProperty(
        disk, CFSTR(kIOBlockStorageDriverStatisticsKey), kCFAllocatorDefault, 0);
    const auto add = [&](CFStringRef key, uint64_t *sum) {
      int64_t bytes = 0;
      const bool told = get_number(statistics, key, &bytes);
      *sum = told && *sum != kUnknown ? *sum + static_cast<uint64_t>(bytes) : kUnknown;
    };
    add(CFSTR(kIOBlockStorageDriverStatisticsBytesReadKey), &note->disk_read);
    add(CFSTR(kIOBlockStorageDriverStatisticsBytesWrittenKey), &note->disk_written);
    if (statistics != nullptr) CFRelease(statistics);
  }
}

// The kernel answers host_statistics64 only a few times per second, for all programs together, and
// repeats the last answer otherwise. That would hide up to a second of swapping. Every counter but
// the one of the decompressions is also a sysctl, which is always fresh. These tell how many pages
// have left the compressor since the old answer: more than a few, and the number is not known.
uint64_t swapped_pages(const vm_statistics64 &old) {
  uint64_t fresh[5] = {};
  const char *const names[] = {"vm.compressor_input_bytes", "vm.compressor.swapper.swapouts_total",
                               "vm.compressor.swapper.swapins_total",
                               "vm.compressor.pages_compressed_incore",
                               "vm.compressor.pages_swapped"};
  for (size_t i = 0; i < std::size(names); i++) {
    size_t size = sizeof(fresh[i]);
    if (sysctlbyname(names[i], &fresh[i], &size, nullptr, 0) != 0) return kUnknown;
  }
  const uint64_t compressed = fresh[0] / vm_page_size;
  const auto entered = static_cast<int64_t>(compressed - old.compressions);
  const auto more_inside = static_cast<int64_t>(
      fresh[3] + fresh[4] - old.total_uncompressed_pages_in_compressor - old.swapped_count);
  if (std::abs(entered - more_inside) > kUnsurePages) return kUnknown;
  return compressed + fresh[1] + fresh[2] + old.decompressions;
}

void ask_memory(Note *note) {
  vm_statistics64 memory{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  note->swapped = kUnknown;
  note->free_bytes = 0;
  if (host_statistics64(sources().host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&memory),
                        &count) != KERN_SUCCESS) {
    return;
  }
  note->swapped = swapped_pages(memory);
  // pages of files can be dropped at once; those read ahead count as free and as pages of files
  const uint64_t pages = uint64_t{memory.free_count} - memory.speculative_count +
                         memory.external_page_count + memory.purgeable_count;
  note->free_bytes = pages * vm_page_size;
}

// What another process knows. To ask it can take milliseconds when all cores are busy, but whether
// there is something new is in shared memory, so it is asked only then.
class Fact {
 public:
  Fact(const char *news, uint64_t (*ask)(int token)) : ask_(ask) {
    if (notify_register_check(news, &token_) != NOTIFY_STATUS_OK) token_ = NOTIFY_TOKEN_INVALID;
  }
  uint64_t get() {
    const std::lock_guard<std::mutex> lock(mutex_);
    int news = 1;
    if (notify_check(token_, &news) != NOTIFY_STATUS_OK || news != 0 || answer_ == kUnknown) {
      answer_ = ask_(token_);
    }
    return answer_;
  }

 private:
  std::mutex mutex_;
  int token_ = NOTIFY_TOKEN_INVALID;
  uint64_t (*ask_)(int token);
  uint64_t answer_ = kUnknown;
};

uint64_t state_of(int token) {
  uint64_t state = 0;
  return notify_get_state(token, &state) == NOTIFY_STATUS_OK ? state : kUnknown;
}

int heat() {
  static Fact fact(kOSThermalNotificationPressureLevelName, state_of);
  const uint64_t level = fact.get();
  return level == kUnknown ? kUnknownHeat : static_cast<int>(level);
}

// There is a notification for this, too (com.apple.iokit.hid.displayStatus), but when caffeinate -u
// wakes the display, it still says asleep.
bool display_asleep() { return CGDisplayIsAsleep(CGMainDisplayID()) != 0; }

bool on_battery() {
  static Fact on_mains(kIOPSNotifyAnyPowerSource, [](int) {
    const CFTypeRef power = IOPSCopyPowerSourcesInfo();
    if (power == nullptr) return kUnknown;
    const bool mains = is_text(IOPSGetProvidingPowerSourceType(power), CFSTR(kIOPSACPowerValue));
    CFRelease(power);
    return uint64_t{mains};
  });
  return on_mains.get() != 1;
}

bool low_power() {
  const Sources &all = sources();
  return all.process == nullptr ||
         reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(all.process, all.low_power);
}

// The GPU time of each program. The system tells it for each queue of commands, and forgets it with
// the queue. So the sum would shrink whenever a program ends, and this adds up what the queues
// gained from note to note instead.
class GpuTimes {
 public:
  void ask(Note *note) {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::map<uint64_t, Program> now;
    note->gpu_s = note->own_gpu_s = kUnknownTime;
    note->gpu_ended = kUnknown;
    if (!look(&now)) return;
    for (const auto &[id, program] : now) {
      const int64_t more = gained(programs_[id].queues, program.queues);
      all_ += more;
      if (program.process == getpid()) own_ += more;
    }
    for (const auto &[id, program] : programs_) {
      ended_ += !now.contains(id) && program.process != getpid();
    }
    programs_ = std::move(now);
    note->gpu_s = static_cast<double>(all_) / 1e9;
    note->own_gpu_s = static_cast<double>(own_) / 1e9;
    note->gpu_ended = ended_;
  }

 private:
  struct Program {
    pid_t process = 0;
    std::vector<int64_t> queues;  // nanoseconds, the largest first
  };

  // A queue has no name. So each is taken for the one that had the most, but not more than it has
  // now; those that are left are gone.
  static int64_t gained(const std::vector<int64_t> &before, const std::vector<int64_t> &after) {
    int64_t sum = 0;
    auto old = before.begin();
    for (const int64_t time : after) {
      old = std::find_if(old, before.end(), [&](int64_t had) { return had <= time; });
      sum += time - (old == before.end() ? 0 : *old++);
    }
    return sum;
  }

  static bool ask_queues(io_service_t window, std::vector<int64_t> *queues) {
    const CFTypeRef usage =
        IORegistryEntryCreateCFProperty(window, CFSTR("AppUsage"), kCFAllocatorDefault, 0);
    if (usage == nullptr) return false;
    bool told = CFGetTypeID(usage) == CFArrayGetTypeID();
    if (told) {
      const auto list = static_cast<CFArrayRef>(usage);
      for (CFIndex i = 0; i < CFArrayGetCount(list) && told; i++) {
        told = get_number(CFArrayGetValueAtIndex(list, i), CFSTR("accumulatedGPUTime"),
                          &queues->emplace_back());
      }
    }
    CFRelease(usage);
    std::sort(queues->rbegin(), queues->rend());
    return told;
  }

  static bool ask_process(io_service_t window, pid_t *process) {
    const CFTypeRef creator = IORegistryEntryCreateCFProperty(
        window, CFSTR("IOUserClientCreator"), kCFAllocatorDefault, 0);  // "pid 610, WindowServer"
    if (creator == nullptr) return false;
    char name[200];
    const bool told = CFGetTypeID(creator) == CFStringGetTypeID() &&
                      CFStringGetCString(static_cast<CFStringRef>(creator), name, sizeof(name),
                                         kCFStringEncodingUTF8) &&
                      std::sscanf(name, "pid %d,", process) == 1;
    CFRelease(creator);
    return told;
  }

  // Every program that uses the GPU has a window to it. One that is just ending tells nothing, but
  // if none does, the times are unknown.
  bool look(std::map<uint64_t, Program> *all) const {
    io_iterator_t windows = IO_OBJECT_NULL;
    if (IORegistryEntryGetChildIterator(sources().gpu, kIOServicePlane, &windows) !=
        KERN_SUCCESS) {
      return false;
    }
    while (const io_service_t window = IOIteratorNext(windows)) {
      uint64_t id = 0;
      Program program;
      if (IORegistryEntryGetRegistryEntryID(window, &id) == KERN_SUCCESS &&
          ask_queues(window, &program.queues)) {
        const auto known = programs_.find(id);
        if (known != programs_.end()) program.process = known->second.process;
        if (known != programs_.end() || ask_process(window, &program.process)) {
          all->emplace(id, std::move(program));
        }
      }
      IOObjectRelease(window);
    }
    const bool complete = IOIteratorIsValid(windows);
    IOObjectRelease(windows);
    return complete && !all->empty();
  }

  std::mutex mutex_;
  std::map<uint64_t, Program> programs_;  // by a number that the system uses only once
  int64_t all_ = 0, own_ = 0;
  uint64_t ended_ = 0;
};

void ask_gpu(Note *note) {
  static GpuTimes times;
  times.ask(note);
}

// The first look is slow, so it happens before main() and not within a measurement.
[[maybe_unused]] const Note kFirst = take_note();

// How fast a counter grew; not a number if it is unknown or went backwards.
double growth(uint64_t before, uint64_t after, double seconds) {
  if (before == kUnknown || after == kUnknown || after < before) return kUnknownTime;
  return static_cast<double>(after - before) / seconds;
}
double growth(double before, double after, double seconds) {
  return after >= before ? (after - before) / seconds : kUnknownTime;
}

template <typename... Numbers>
std::string text(const char *format, Numbers... numbers) {
  char line[400];
  std::snprintf(line, sizeof(line), format, numbers...);
  return line;
}

// A file in the address space, which does not read it.
class Mapping {
 public:
  explicit Mapping(const std::string &path) {
    const int file = open(path.c_str(), O_RDONLY);
    if (file < 0) throw std::runtime_error("cannot open " + path);
    struct stat about {};
    const bool known = fstat(file, &about) == 0;
    if (known && about.st_size > 0) {
      size_ = static_cast<size_t>(about.st_size);
      start_ = mmap(nullptr, size_, PROT_READ, MAP_SHARED, file, 0);
    }
    close(file);
    if (!known || start_ == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  }
  ~Mapping() {
    if (size_ > 0) munmap(start_, size_);
  }
  Mapping(const Mapping &) = delete;
  Mapping &operator=(const Mapping &) = delete;

  size_t size() const { return size_; }

  // The share of the pages that hold these bytes.
  double cached(size_t offset, size_t bytes) const {
    const size_t first = offset / vm_page_size, end = (offset + bytes - 1) / vm_page_size + 1;
    char pages[4096];
    size_t found = 0;
    for (size_t at = first; at < end; at += sizeof(pages)) {
      const size_t count = std::min(sizeof(pages), end - at);
      if (mincore(static_cast<char *>(start_) + at * vm_page_size, count * vm_page_size, pages) !=
          0) {
        throw std::runtime_error("cannot tell what the page cache holds");
      }
      found += static_cast<size_t>(
          std::count_if(pages, pages + count, [](char page) { return page & MINCORE_INCORE; }));
    }
    return static_cast<double>(found) / static_cast<double>(end - first);
  }

  // Writes what is not on the disk yet, so that no data is lost, and forgets the pages.
  void drop() const { msync(start_, size_, MS_SYNC | MS_INVALIDATE); }

 private:
  void *start_ = nullptr;
  size_t size_ = 0;
};

Note ask_all() {
  Note note{};
  note.ns = to_ns(mach_absolute_time());
  note.cpu_s = cpu_time();
  ask_disks(&note);
  rusage_info_v4 own{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&own)) == 0) {
    note.own_cpu_s = static_cast<double>(to_ns(own.ri_user_time + own.ri_system_time)) / 1e9;
    note.own_disk_read = own.ri_diskio_bytesread;
  } else {
    note.own_cpu_s = kUnknownTime;
    note.own_disk_read = kUnknown;
  }
  ask_memory(&note);
  note.heat = heat();
  note.on_battery = on_battery();
  note.display_asleep = display_asleep();
  note.low_power = low_power();
  return note;
}

}  // namespace

// When all cores are busy, the system may stop this program between the clock and the counters,
// for up to a quarter of a second. Such a note would be wrong, but right after it there is time.
Note take_note() {
  Note note{};
  bool at_once = false;
  for (int i = 0; i < 5 && !at_once; i++) {
    note = ask_all();
    at_once = to_ns(mach_absolute_time()) - note.ns < kAtOnce;
  }
  if (!at_once) note.cpu_s = kUnknownTime;
  ask_gpu(&note);  // takes longer than all the rest, and need not be at once with it
  return note;
}

std::vector<std::string> problems(const Note &before, const Note &after, const Limits &limits) {
  std::vector<std::string> found;
  if (after.ns > before.ns) {
    const double seconds = static_cast<double>(after.ns - before.ns) / 1e9;
    const double cores = growth(before.cpu_s, after.cpu_s, seconds) -
                         growth(before.own_cpu_s, after.own_cpu_s, seconds);
    if (std::isnan(cores)) {
      found.push_back("the CPU time is unknown");
    } else if (cores > limits.other_cores) {
      found.push_back(text("other programs kept %.2f cores busy", cores));
    } else if (cores < -limits.other_cores) {
      found.push_back(text("this program used %.2f cores more than all together", -cores));
    }

    const double gpu = growth(before.gpu_s, after.gpu_s, seconds) -
                       growth(before.own_gpu_s, after.own_gpu_s, seconds);
    const double ended = growth(before.gpu_ended, after.gpu_ended, 1);
    if (std::isnan(gpu) || std::isnan(ended)) {
      found.push_back("the GPU time is unknown");
    } else if (gpu > limits.other_gpu) {
      found.push_back(text("other programs used the GPU %.0f%% of the time", 100 * gpu));
    } else if (ended > 0) {
      found.push_back(text("the GPU time of other programs that ended (%.0f) is unknown", ended));
    }

    // the note does not tell how much of the writing was done by this program
    const auto most = static_cast<double>(limits.other_disk_per_s);
    const double read = growth(before.disk_read, after.disk_read, seconds) -
                        growth(before.own_disk_read, after.own_disk_read, seconds);
    const double written = growth(before.disk_written, after.disk_written, seconds);
    if (std::isnan(read) || std::isnan(written)) {
      found.push_back("the use of the disk is unknown");
    } else if (std::max(read, 0.0) + written > most) {
      found.push_back(text("other programs read %.0f MB/s, and all together wrote %.0f MB/s",
                           std::max(read, 0.0) / 1e6, written / 1e6));
    }
    if (read < -most) {
      found.push_back(text("this program read %.0f MB/s from another disk", -read / 1e6));
    }

    const double pages = growth(before.swapped, after.swapped, seconds);
    if (std::isnan(pages)) {
      found.push_back("the swapping is unknown");
    } else if (pages > static_cast<double>(limits.swapped_per_s)) {
      found.push_back(text("%.0f pages/s were swapped or compressed", pages));
    }
  } else {
    found.push_back("no time passed between the notes");
  }

  if (before.heat < 0 || after.heat < 0) {
    found.push_back("the heat is unknown");
  } else if (const int heat = std::max(before.heat, after.heat); heat > 0) {
    found.push_back(text("the system slows down because of heat, level %d", heat));
  }
  if (before.on_battery || after.on_battery) found.push_back("on battery");
  if (before.display_asleep || after.display_asleep) found.push_back("the display is asleep");
  if (before.low_power || after.low_power) found.push_back("the low power mode is on");
  return found;
}

double cached_share(const std::string &path, uint64_t offset, uint64_t bytes) {
  const Mapping file(path);
  if (bytes == 0 || offset > file.size() || bytes > file.size() - offset) {
    throw std::runtime_error(path + " has no such part");
  }
  return file.cached(offset, bytes);
}

double drop_from_cache(const std::string &path) {
  const Mapping file(path);
  if (file.size() == 0) return 0;
  file.drop();  // the share tells whether it worked
  return file.cached(0, file.size());
}

std::string as_json(const Note &note) {
  const auto count = [](uint64_t value) {
    return value == kUnknown ? "null" : std::to_string(value);
  };
  const auto time = [](double value) {
    return std::isnan(value) ? "null" : text("%.6f", value);
  };
  const auto yes = [](bool value) { return value ? "true" : "false"; };
  return "{\"ns\": " + count(note.ns) + ", \"cpu_s\": " + time(note.cpu_s) +
         ", \"own_cpu_s\": " + time(note.own_cpu_s) + ", \"swapped\": " + count(note.swapped) +
         ", \"disk_read\": " + count(note.disk_read) +
         ", \"disk_written\": " + count(note.disk_written) +
         ", \"own_disk_read\": " + count(note.own_disk_read) +
         ", \"free_bytes\": " + count(note.free_bytes) +
         ", \"heat\": " + (note.heat < 0 ? "null" : std::to_string(note.heat)) +
         ", \"on_battery\": " + yes(note.on_battery) +
         ", \"display_asleep\": " + yes(note.display_asleep) +
         ", \"low_power\": " + yes(note.low_power) + ", \"gpu_s\": " + time(note.gpu_s) +
         ", \"own_gpu_s\": " + time(note.own_gpu_s) +
         ", \"gpu_ended\": " + count(note.gpu_ended) + "}";
}

}  // namespace rowhide
