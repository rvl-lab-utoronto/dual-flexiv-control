#define _GNU_SOURCE

/*
 * Opt-in pthread mutex timing probe for gripper_tracking_test.py.
 *
 * Build as a shared object and load with LD_PRELOAD before Python starts. The
 * Python test enables collection only around its single measured Gripper::Move
 * call, so background RDK/DDS threads and setup/teardown locks are excluded.
 */

#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <time.h>

#define MAX_LOCK_EVENTS 512

struct lock_event {
    pthread_mutex_t *mutex;
    uint64_t acquired_ns;
    int completed;
};

static int (*real_mutex_lock)(pthread_mutex_t *);
static int (*real_mutex_unlock)(pthread_mutex_t *);
static _Thread_local int trace_this_thread;
static _Thread_local int resolving_symbols;
static _Thread_local struct lock_event events[MAX_LOCK_EVENTS];
static _Thread_local uint64_t event_count;
static _Thread_local uint64_t lock_calls;
static _Thread_local uint64_t total_wait_ns;
static _Thread_local uint64_t max_wait_ns;
static _Thread_local uint64_t completed_holds;
static _Thread_local uint64_t max_hold_ns;
static _Thread_local uint64_t dropped_events;

static uint64_t monotonic_ns(void)
{
    struct timespec value;
    clock_gettime(CLOCK_MONOTONIC, &value);
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) + (uint64_t)value.tv_nsec;
}

static void resolve_symbols(void)
{
    if (real_mutex_lock != NULL && real_mutex_unlock != NULL) {
        return;
    }
    if (resolving_symbols) {
        return;
    }
    resolving_symbols = 1;
    real_mutex_lock = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_lock");
    real_mutex_unlock = (int (*)(pthread_mutex_t *))dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    resolving_symbols = 0;
}

__attribute__((constructor)) static void initialize_probe(void)
{
    resolve_symbols();
}

int pthread_mutex_lock(pthread_mutex_t *mutex)
{
    uint64_t start_ns = 0;
    uint64_t acquired_ns;
    int result;

    if (real_mutex_lock == NULL) {
        resolve_symbols();
    }
    if (trace_this_thread) {
        start_ns = monotonic_ns();
    }
    result = real_mutex_lock(mutex);
    if (!trace_this_thread || result != 0) {
        return result;
    }

    acquired_ns = monotonic_ns();
    lock_calls += 1;
    total_wait_ns += acquired_ns - start_ns;
    if (acquired_ns - start_ns > max_wait_ns) {
        max_wait_ns = acquired_ns - start_ns;
    }
    if (event_count < MAX_LOCK_EVENTS) {
        events[event_count].mutex = mutex;
        events[event_count].acquired_ns = acquired_ns;
        events[event_count].completed = 0;
        event_count += 1;
    } else {
        dropped_events += 1;
    }
    return result;
}

int pthread_mutex_unlock(pthread_mutex_t *mutex)
{
    uint64_t unlock_ns = 0;
    uint64_t index;
    int result;

    if (real_mutex_unlock == NULL) {
        resolve_symbols();
    }
    if (trace_this_thread) {
        unlock_ns = monotonic_ns();
        for (index = event_count; index > 0; --index) {
            struct lock_event *event = &events[index - 1];
            if (!event->completed && event->mutex == mutex) {
                uint64_t hold_ns = unlock_ns - event->acquired_ns;
                event->completed = 1;
                completed_holds += 1;
                if (hold_ns > max_hold_ns) {
                    max_hold_ns = hold_ns;
                }
                break;
            }
        }
    }
    result = real_mutex_unlock(mutex);
    return result;
}

void gripper_mutex_probe_begin(void)
{
    uint64_t index;

    trace_this_thread = 0;
    event_count = 0;
    lock_calls = 0;
    total_wait_ns = 0;
    max_wait_ns = 0;
    completed_holds = 0;
    max_hold_ns = 0;
    dropped_events = 0;
    for (index = 0; index < MAX_LOCK_EVENTS; ++index) {
        events[index].mutex = NULL;
        events[index].acquired_ns = 0;
        events[index].completed = 0;
    }
    trace_this_thread = 1;
}

void gripper_mutex_probe_end(void)
{
    trace_this_thread = 0;
}

uint64_t gripper_mutex_probe_lock_calls(void)
{
    return lock_calls;
}

uint64_t gripper_mutex_probe_wait_ns(void)
{
    return total_wait_ns;
}

uint64_t gripper_mutex_probe_max_wait_ns(void)
{
    return max_wait_ns;
}

uint64_t gripper_mutex_probe_completed_holds(void)
{
    return completed_holds;
}

uint64_t gripper_mutex_probe_max_hold_ns(void)
{
    return max_hold_ns;
}

uint64_t gripper_mutex_probe_dropped_events(void)
{
    return dropped_events;
}
