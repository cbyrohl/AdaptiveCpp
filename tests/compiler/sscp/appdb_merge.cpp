// REQUIRES: system-linux
// RUN: %acpp %s -o %t --acpp-targets=generic -O2 -UNDEBUG
// RUN: %t %t.db
// Overlapping sessions start from the same generation. [AI-Codex/GPT-6]

#include <cassert>
#include <cstdio>
#include <fcntl.h>
#include <hipSYCL/common/appdb.hpp>
#include <sys/file.h>
#include <unistd.h>

using namespace hipsycl::common::db;
using id = hipsycl::rt::kernel_configuration::id_type;

static void add(appdb &session, id key, int arg) {
  session.read_write_access([&](appdb_data &db) {
    db.binaries[key].jit_cache_filename = std::to_string(key[0]) + ".jit";
    db.kernels[key].retained_argument_indices = {arg};
    db.kernels[key].is_free_of_indirect_access = true;
    db.scheduling_objects[key].is_free_of_indirect_access = true;
  });
}

static void record(appdb &session, int n, int slot, uint64_t value) {
  session.read_write_access([&](appdb_data &db) {
    auto &k = db.kernels[id{3, 0}];
    if (k.first_iads_invocation_run == kernel_entry::no_usage)
      k.first_iads_invocation_run = db.content_version;
    k.num_registered_invocations += n;
    k.kernel_args.resize(1);
    auto &arg = k.kernel_args.front();
    arg.common_values[slot] = {value, arg.common_values[slot].count + n,
                               k.num_registered_invocations};
    arg.was_specialized[slot] = slot == 1;
  });
}

int main(int, char **argv) {
  const std::string path = argv[1];
  std::remove(path.c_str());
  for (uint64_t n : {kernel_entry::no_usage, uint64_t{256}, uint64_t{65536}}) {
    kernel_entry entry;
    entry.first_iads_invocation_run = n;
    auto result = msgpack::unpack<kernel_entry>(msgpack::pack(entry));
    assert(result.first_iads_invocation_run == n);
  }
  const id a{1, 0}, b{2, 0};
  {
    appdb seed{path};
    record(seed, 10, 0, 42);
  }
  {
    appdb last{path}, first{path};
    add(first, a, 1);
    add(last, b, 2);
    record(first, 5, 0, 42);
    record(last, 3, 0, 42);
    record(first, 2, 1, 7);
    record(last, 1, 1, 8);
  }
  appdb reader{path};
  reader.read_access([&](const appdb_data &db) {
    assert(db.content_version == 3);
    for (auto key : {a, b}) {
      assert(db.binaries.at(key).jit_cache_filename ==
             std::to_string(key[0]) + ".jit");
      const auto &kernel = db.kernels.at(key);
      assert(kernel.retained_argument_indices.at(0) == key[0]);
      assert(kernel.is_free_of_indirect_access);
      assert(db.scheduling_objects.at(key).is_free_of_indirect_access);
      assert(kernel.first_iads_invocation_run == kernel_entry::no_usage);
    }
    const auto &k = db.kernels.at(id{3, 0});
    assert(k.num_registered_invocations == 21);
    assert(k.first_iads_invocation_run == 0);
    const auto &arg = k.kernel_args.at(0);
    int found = 0;
    for (int i = 0; i < kernel_arg_entry::max_tracked_values; ++i) {
      const auto &s = arg.common_values[i];
      if (!s.count)
        continue;
      assert((s.value == 42 && s.count == 18 && s.last_used == 20) ||
             (s.value == 7 && s.count == 2 && s.last_used == 17) ||
             (s.value == 8 && s.count == 1 && s.last_used == 21));
      assert(arg.was_specialized[i] == (s.value != 42));
      ++found;
    }
    assert(found == 3);
  });
  {
    appdb last{path}, first{path};
    add(first, a, 3);
    add(last, a, 4);
  }
  appdb check{path};
  check.read_access([&](const appdb_data &db) {
    auto it = db.binaries.find(a);
    assert(it == db.binaries.end() || it->second.jit_cache_filename.empty());
    assert(db.binaries.count(b) == 1);
    assert(db.content_version == 5);
  });

  // A competing writer that holds the lock past the deadline must leave
  // the last complete index readable. [AI-Codex/GPT-6]
  int fd = open((path + ".lock").c_str(), O_RDWR);
  assert(fd >= 0);
  int status = flock(fd, LOCK_EX | LOCK_NB);
  assert(status == 0);
  {
    appdb blocked{path};
    add(blocked, b, 9);
  }
  close(fd);
  appdb after_timeout{path};
  after_timeout.read_access([&](const appdb_data &db) {
    assert(db.content_version == 5);
    assert(db.kernels.at(b).retained_argument_indices.at(0) == 2);
  });
  {
    appdb stale{path};
    add(stale, a, 1);
    std::remove(path.c_str());
  }
  assert(access(path.c_str(), F_OK) != 0);

  // A new value in an earlier slot must not evict a value also seen by
  // the incoming worker before its count has been merged.
  {
    appdb last{path}, first{path};
    for (int i = 0; i < kernel_arg_entry::max_tracked_values; ++i)
      record(first, 1, i, i);
    record(last, 1, 0, 9);
    record(last, 1, 1, 0);
  }
  appdb full{path};
  full.read_access([](const appdb_data &db) {
    const auto &arg = db.kernels.at(id{3, 0}).kernel_args.at(0);
    bool combined = false;
    for (const auto &s : arg.common_values)
      if (s.value == 0 && s.count == 2)
        combined = true;
    assert(combined);
  });
}
