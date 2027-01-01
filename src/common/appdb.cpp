/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#include "hipSYCL/common/debug.hpp"
#include "hipSYCL/common/appdb.hpp"
#include "hipSYCL/common/filesystem.hpp"
#include "hipSYCL/runtime/kernel_configuration.hpp"
#include <cerrno>
#include <chrono>
#include <fstream>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <type_traits>

namespace hipsycl::common::db {

namespace {

template <class T>
void print_key_value_pair(std::ostream &ostr, const std::string &key,
                          const T &val, int indentation_level) {
  for(int i = 0; i < indentation_level; ++i)
    ostr << "  ";
  ostr << key << ": " << val << std::endl;
}

template <class ArrayT>
void print_array(std::ostream &ostr, const std::string &name, const ArrayT &a,
                 const std::string &element_type_name, int indentation_level) {
  print_key_value_pair(ostr, name, "<array>", indentation_level);
  for(int i = 0; i < a.size(); ++i) {
    if constexpr(std::is_fundamental_v<typename ArrayT::value_type>)
      print_key_value_pair(ostr, std::to_string(i), a[i], indentation_level+1);
    else {
      print_key_value_pair(ostr, std::to_string(i), "<" + element_type_name + ">",
                         indentation_level + 1);
      a[i].dump(ostr, indentation_level + 2);
    }
  }
}
}

void kernel_arg_value_statistics::dump(std::ostream& ostr, int indentation_level) const {
  print_key_value_pair(ostr, "value", value, indentation_level);
  print_key_value_pair(ostr, "count", count, indentation_level);
  print_key_value_pair(ostr, "last_used", last_used, indentation_level);
}

void kernel_arg_entry::dump(std::ostream& ostr, int indentation_level) const {
  print_array(ostr, "common_values", common_values, "arg_statistics", indentation_level);
  print_array(ostr, "was_specialized", was_specialized, "bool", indentation_level);
}

void kernel_entry::dump(std::ostream& ostr, int indentation_level) const {
  print_key_value_pair(ostr, "num_registered_invocations",
                       num_registered_invocations, indentation_level);
  print_array(ostr, "retained_argument_indices", retained_argument_indices,
              "int", indentation_level);
  print_key_value_pair(ostr, "is_free_of_indirect_access",
                       is_free_of_indirect_access, indentation_level);
  print_array(ostr, "kernel_args", kernel_args, "arg_entry", indentation_level);
  print_key_value_pair(ostr, "first_invocation_run",
                       first_iads_invocation_run, indentation_level);
}

void binary_entry::dump(std::ostream& ostr, int indentation_level) const {
  print_key_value_pair(ostr, "jit_cache_filename", jit_cache_filename,
                       indentation_level);
}

void scheduling_object_entry::dump(std::ostream& ostr, int indentation_level) const {
  print_key_value_pair(ostr, "is_free_of_indirect_access",
                       is_free_of_indirect_access, indentation_level);
}

void appdb_data::dump(std::ostream& ostr, int indentation_level) const {
  print_key_value_pair(ostr, "content_version", content_version, indentation_level);
  
  auto get_id_string = [](const rt::kernel_configuration::id_type& id) {
    std::string kernel_name = std::to_string(id[0]);
    for(int i = 1; i < id.size(); ++i)
      kernel_name += "." + std::to_string(id[i]); 
    return kernel_name;
  };
  
  print_key_value_pair(ostr, "kernels", "<map>", indentation_level);

  for(const auto& entry : kernels) {
    std::string kernel_name = get_id_string(entry.first);
    print_key_value_pair(ostr, kernel_name, "<kernel-entry>", indentation_level+1);
    entry.second.dump(ostr, indentation_level+2);
  }

  print_key_value_pair(ostr, "binaries", "<map>", indentation_level);

  for(const auto& entry : binaries) {
    std::string binary_name = get_id_string(entry.first);
    print_key_value_pair(ostr, binary_name, "<binary-entry>", indentation_level+1);
    entry.second.dump(ostr, indentation_level+2);
  }

  print_key_value_pair(ostr, "scheduling_objects", "<map>", indentation_level);

  for(const auto& entry : scheduling_objects) {
    std::string obj_name = get_id_string(entry.first);
    print_key_value_pair(ostr, obj_name, "<scheduling-object-entry>", indentation_level+1);
    entry.second.dump(ostr, indentation_level+2);
  }
}

// Serialize only the final read/merge/replace. The lock must outlive each
// rename of the database, so keep a separate, persistent file. [AI-Codex/GPT-6]
namespace {
class commit_lock {
public:
  explicit commit_lock(const std::string &path) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds{1};
#ifndef _WIN32
    fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0)
      return;
#endif
    do {
#ifdef _WIN32
      handle =
          CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                      OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
      if (handle != INVALID_HANDLE_VALUE) {
        acquired = true;
        return;
      }
      if (GetLastError() != ERROR_SHARING_VIOLATION)
        return;
#else
      if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
        acquired = true;
        return;
      }
      if (errno != EWOULDBLOCK && errno != EINTR)
        return;
#endif
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    } while (std::chrono::steady_clock::now() < deadline);
  }

  commit_lock(const commit_lock &) = delete;
  commit_lock &operator=(const commit_lock &) = delete;
  ~commit_lock() {
#ifdef _WIN32
    if (handle != INVALID_HANDLE_VALUE)
      CloseHandle(handle);
#else
    if (fd >= 0)
      close(fd);
#endif
  }
  bool acquired = false;

private:
#ifdef _WIN32
  HANDLE handle = INVALID_HANDLE_VALUE;
#else
  int fd = -1;
#endif
};

bool read_snapshot(const std::string &path, std::vector<uint8_t> &bytes) {
  std::ifstream file{path, std::ios::binary | std::ios::ate};
  if (!file)
    return !filesystem::exists(path);
  const std::streamsize size = file.tellg();
  if (size <= 0)
    return false;
  bytes.resize(size);
  file.seekg(0);
  return !!file.read(reinterpret_cast<char *>(bytes.data()), size);
}

bool decode(const std::vector<uint8_t> &bytes, appdb_data &data) {
  if (bytes.empty())
    return true;
  std::error_code ec;
  auto snapshot = msgpack::unpack<appdb_data>(bytes, ec);
  if (ec)
    return false;
  data = std::move(snapshot);
  return true;
}

// Slots are local to a process. Match by value and append observations in
// commit order. At capacity keep the most recently observed values.
int find_value(const kernel_arg_entry &arg, uint64_t value) {
  for (int i = 0; i < kernel_arg_entry::max_tracked_values; ++i)
    if (arg.common_values[i].count && arg.common_values[i].value == value)
      return i;
  return -1;
}

void merge_argument(kernel_arg_entry &out, const kernel_arg_entry &arg,
                    const kernel_arg_entry *initial, size_t start,
                    size_t offset) {
  // Update matches before choosing eviction candidates. Otherwise an early
  // insertion could discard history needed by a later slot. [AI-Codex/GPT-6]
  for (bool insert : {false, true}) {
    for (int j = 0; j < kernel_arg_entry::max_tracked_values; ++j) {
      const auto &s = arg.common_values[j];
      if (!s.count || s.last_used <= start)
        continue;

      int slot = find_value(out, s.value);
      if ((slot < 0) != insert)
        continue;

      uint64_t delta = s.count;
      if (initial) {
        int prev = find_value(*initial, s.value);
        if (prev >= 0 && initial->common_values[prev].count < s.count)
          delta -= initial->common_values[prev].count;
      }
      const auto last_used = offset + (s.last_used - start);
      if (slot < 0) {
        slot = 0;
        for (int k = 1; k < kernel_arg_entry::max_tracked_values; ++k)
          if (out.common_values[k].last_used <
              out.common_values[slot].last_used)
            slot = k;
        if (out.common_values[slot].last_used > last_used)
          continue;
        out.common_values[slot] = {s.value, 0, 0};
        out.was_specialized[slot] = false;
      }
      out.common_values[slot].count += delta;
      out.common_values[slot].last_used = last_used;
      out.was_specialized[slot] |= arg.was_specialized[j];
    }
  }
}

void merge_profile(kernel_entry &dest, const kernel_entry &local,
                   const kernel_entry &base) {
  const auto start = base.num_registered_invocations;
  if (local.num_registered_invocations <= start)
    return;
  if (dest.first_iads_invocation_run == kernel_entry::no_usage)
    dest.first_iads_invocation_run = local.first_iads_invocation_run;
  dest.kernel_args.resize(local.kernel_args.size());
  for (size_t i = 0; i < local.kernel_args.size(); ++i) {
    const auto &arg = local.kernel_args[i];
    auto &out = dest.kernel_args[i];
    const auto *initial =
        i < base.kernel_args.size() ? &base.kernel_args[i] : nullptr;
    merge_argument(out, arg, initial, start, dest.num_registered_invocations);
  }
  dest.num_registered_invocations += local.num_registered_invocations - start;
}

void merge(appdb_data &disk, const appdb_data &local, const appdb_data &base) {
  const kernel_entry empty;
  for (const auto &[id, record] : local.kernels) {
    auto before = base.kernels.find(id);
    auto &dest = disk.kernels[id];
    const auto &initial = before == base.kernels.end() ? empty : before->second;
    merge_profile(dest, record, initial);

    // A compiled binary and its argument mapping must be reused together.
    auto binary = local.binaries.find(id);
    if (binary == local.binaries.end())
      continue;
    auto [pos, added] = disk.binaries.emplace(id, binary->second);
    if (added) {
      dest.retained_argument_indices = record.retained_argument_indices;
      dest.is_free_of_indirect_access = record.is_free_of_indirect_access;
    } else {
      if (pos->second.jit_cache_filename != binary->second.jit_cache_filename ||
          dest.retained_argument_indices != record.retained_argument_indices) {
        // Either process may have published the file last. Force recompilation.
        pos->second.jit_cache_filename.clear();
      }
      dest.is_free_of_indirect_access &= record.is_free_of_indirect_access;
    }
  }
  for (const auto &[id, record] : local.scheduling_objects) {
    auto [pos, added] = disk.scheduling_objects.emplace(id, record);
    if (!added)
      pos->second.is_free_of_indirect_access &=
          record.is_free_of_indirect_access;
  }
}
} // namespace

appdb::appdb(const std::string &db_path)
    : _lock{0}, _was_modified{false}, _db_path{db_path} {
  if (!read_snapshot(_db_path, _initial) || !decode(_initial, _data))
    _db_path.clear();
}

appdb::~appdb() {
  if (!_was_modified || _db_path.empty())
    return;

  try {
    commit_lock lock{_db_path + ".lock"};
    if (!lock.acquired)
      return;
    std::vector<uint8_t> current;
    if (!read_snapshot(_db_path, current))
      return;
    if (current != _initial) {
      appdb_data latest, base;
      // A missing or rolled-back generation can indicate a cache reset.
      if (!decode(current, latest) ||
          latest.content_version <= _data.content_version ||
          !decode(_initial, base))
        return;
      merge(latest, _data, base);
      _data = std::move(latest);
    }
    ++_data.content_version;
    auto bytes = msgpack::pack(_data);
    filesystem::atomic_write(_db_path, std::string(bytes.begin(), bytes.end()));
  } catch (const std::exception &) {
    // Persistence is best effort. A failed save must not terminate the program.
  }
}

} // namespace hipsycl::common::db
