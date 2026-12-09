//! The few C library entry points the emulator calls directly.
//!
//! Everything else (KVM interface, device models, X11 client, PNG encoder) is
//! written in this crate; these are only the operating system calls, so the
//! binary has no dependency besides the C library every Linux system ships.

#![allow(non_camel_case_types, dead_code)]

pub use std::ffi::{c_char, c_int, c_long, c_ulong, c_void};

pub type c_uchar = u8;
pub type c_ushort = u16;
pub type c_uint = u32;
pub type size_t = usize;
pub type ssize_t = isize;
pub type off_t = i64;
pub type pid_t = i32;
pub type time_t = i64;
pub type mode_t = u32;
pub type socklen_t = u32;
pub type sigset_t = [u64; 16];

pub const O_RDONLY: c_int = 0;
pub const O_WRONLY: c_int = 1;
pub const O_RDWR: c_int = 2;
pub const O_CREAT: c_int = 0o100;
pub const O_EXCL: c_int = 0o200;
pub const O_TRUNC: c_int = 0o1000;
pub const O_APPEND: c_int = 0o2000;
pub const O_NONBLOCK: c_int = 0o4000;
pub const O_CLOEXEC: c_int = 0o2000000;

pub const PROT_READ: c_int = 1;
pub const PROT_WRITE: c_int = 2;
pub const MAP_SHARED: c_int = 1;
pub const MAP_PRIVATE: c_int = 2;
pub const MAP_FIXED: c_int = 0x10;
pub const MAP_ANONYMOUS: c_int = 0x20;
pub const MAP_NORESERVE: c_int = 0x4000;
pub const MAP_FAILED: *mut c_void = !0 as *mut c_void;
pub const MADV_HUGEPAGE: c_int = 14;

pub const CLOCK_MONOTONIC: c_int = 1;
pub const CLOCK_REALTIME: c_int = 0;

pub const EINTR: i32 = 4;
pub const EAGAIN: i32 = 11;
pub const ENOENT: i32 = 2;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const EBUSY: i32 = 16;

pub const SIG_BLOCK: c_int = 0;
pub const SIG_UNBLOCK: c_int = 1;
pub const SIG_SETMASK: c_int = 2;
pub const SIGUSR1: c_int = 10;
pub const SIGUSR2: c_int = 12;

/// A shared memory segment made only for the caller, and what `shmctl` is
/// asked for below.
pub const IPC_PRIVATE: c_int = 0;
pub const IPC_CREAT: c_int = 0o1000;
pub const IPC_RMID: c_int = 0;

/// Restart interrupted system calls after the handler returns.
pub const SA_RESTART: c_int = 0x1000_0000;

pub const AF_UNIX: c_int = 1;
pub const AF_INET: c_int = 2;
pub const SOCK_STREAM: c_int = 1;
pub const SOCK_SEQPACKET: c_int = 5;
pub const SHUT_RDWR: c_int = 2;
pub const SOL_SOCKET: c_int = 1;
pub const SO_REUSEADDR: c_int = 2;

pub const F_GETFL: c_int = 3;
pub const F_SETFL: c_int = 4;

pub const POLLIN: c_short = 0x001;
pub const POLLPRI: c_short = 0x002;
pub const POLLOUT: c_short = 0x004;
pub const POLLERR: c_short = 0x008;
pub const POLLHUP: c_short = 0x010;

pub type c_short = i16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct timespec {
    pub tv_sec: time_t,
    pub tv_nsec: c_long,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct pollfd {
    pub fd: c_int,
    pub events: c_short,
    pub revents: c_short,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct sockaddr {
    pub sa_family: c_ushort,
    pub sa_data: [c_char; 14],
}

/// `sockaddr_un`: 2-byte family plus a 108-byte path.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct sockaddr_un {
    pub sun_family: c_ushort,
    pub sun_path: [c_char; 108],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct iovec {
    pub iov_base: *mut c_void,
    pub iov_len: size_t,
}

/// `struct sigaction` as the C library lays it out for x86-64.
#[repr(C)]
pub struct SigAction {
    /// Handler address, or `SIG_IGN` (1) / `SIG_DFL` (0).
    pub handler: usize,
    pub mask: sigset_t,
    pub flags: c_int,
    pub restorer: usize,
}

impl Default for SigAction {
    fn default() -> Self {
        SigAction { handler: 0, mask: [0; 16], flags: 0, restorer: 0 }
    }
}

/// `struct stat` as the x86-64 ABI lays it out; only the fields the emulator
/// reads are named, the rest is kept so the size is right (144 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Stat {
    pub st_dev: u64,
    pub st_ino: u64,
    pub st_nlink: u64,
    pub st_mode: u32,
    pub st_uid: u32,
    pub st_gid: u32,
    __pad0: i32,
    pub st_rdev: u64,
    pub st_size: i64,
    pub st_blksize: i64,
    pub st_blocks: i64,
    pub st_atime: timespec,
    pub st_mtime: timespec,
    pub st_ctime: timespec,
    __reserved: [u64; 3],
}

impl Stat {
    /// True for a regular file.
    pub fn is_reg(&self) -> bool {
        self.st_mode & 0o170_000 == 0o100_000
    }

    /// True for a block device.
    pub fn is_blk(&self) -> bool {
        self.st_mode & 0o170_000 == 0o060_000
    }
}

extern "C" {
    pub fn open(path: *const c_char, flags: c_int, ...) -> c_int;
    pub fn sigaction(sig: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
    pub fn fstat(fd: c_int, buf: *mut Stat) -> c_int;
    pub fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn read(fd: c_int, buf: *mut c_void, count: size_t) -> ssize_t;
    pub fn write(fd: c_int, buf: *const c_void, count: size_t) -> ssize_t;
    pub fn pread(fd: c_int, buf: *mut c_void, count: size_t, offset: off_t) -> ssize_t;
    pub fn pwrite(fd: c_int, buf: *const c_void, count: size_t, offset: off_t) -> ssize_t;
    pub fn mmap(
        addr: *mut c_void,
        len: size_t,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: off_t,
    ) -> *mut c_void;
    pub fn munmap(addr: *mut c_void, len: size_t) -> c_int;
    pub fn madvise(addr: *mut c_void, len: size_t, advice: c_int) -> c_int;
    pub fn msync(addr: *mut c_void, len: size_t, flags: c_int) -> c_int;
    pub fn clock_gettime(clk: c_int, tp: *mut timespec) -> c_int;
    pub fn nanosleep(rqtp: *const timespec, rmtp: *mut timespec) -> c_int;
    pub fn getpid() -> pid_t;
    pub fn gettid() -> pid_t;
    pub fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    pub fn pthread_kill(thread: c_ulong, sig: c_int) -> c_int;
    pub fn pthread_self() -> c_ulong;
    pub fn pthread_sigmask(how: c_int, set: *const sigset_t, oldset: *mut sigset_t) -> c_int;
    pub fn sigfillset(set: *mut sigset_t) -> c_int;
    pub fn poll(fds: *mut pollfd, nfds: c_ulong, timeout: c_int) -> c_int;
    pub fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
    pub fn connect(fd: c_int, addr: *const sockaddr, len: socklen_t) -> c_int;
    pub fn bind(fd: c_int, addr: *const sockaddr, len: socklen_t) -> c_int;
    pub fn listen(fd: c_int, backlog: c_int) -> c_int;
    pub fn accept(fd: c_int, addr: *mut sockaddr, len: *mut socklen_t) -> c_int;
    pub fn recv(fd: c_int, buf: *mut c_void, len: size_t, flags: c_int) -> ssize_t;
    pub fn send(fd: c_int, buf: *const c_void, len: size_t, flags: c_int) -> c_int;
    pub fn shutdown(fd: c_int, how: c_int) -> c_int;
    pub fn setsockopt(fd: c_int, level: c_int, opt: c_int, val: *const c_void, len: socklen_t) -> c_int;
    pub fn unlink(path: *const c_char) -> c_int;
    pub fn shmget(key: c_int, size: size_t, flags: c_int) -> c_int;
    pub fn shmat(id: c_int, addr: *const c_void, flags: c_int) -> *mut c_void;
    pub fn shmctl(id: c_int, cmd: c_int, buf: *mut c_void) -> c_int;
    pub fn shmdt(addr: *const c_void) -> c_int;
    pub fn getaddrinfo(node: *const c_char, service: *const c_char, hints: *const c_void, res: *mut *mut c_void) -> c_int;
}

/// Monotonic time in nanoseconds since an arbitrary point.
#[inline]
pub fn now_ns() -> u64 {
    let mut ts = timespec::default();
    // SAFETY: valid pointer to a timespec.
    unsafe {
        clock_gettime(CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Wall clock time in nanoseconds since the Unix epoch.
#[inline]
pub fn realtime_ns() -> u64 {
    let mut ts = timespec::default();
    // SAFETY: valid pointer to a timespec.
    unsafe {
        clock_gettime(CLOCK_REALTIME, &mut ts);
    }
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Opens a file; the error carries the operating system's reason.
pub fn open_path(path: &std::ffi::CStr, flags: c_int) -> std::io::Result<c_int> {
    // SAFETY: `path` is NUL-terminated and no third argument is consumed
    // because no create mode is passed by the callers.
    let fd = unsafe { open(path.as_ptr(), flags | O_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(fd)
}

/// Reads the attributes of an open descriptor.
pub fn fstat_fd(fd: c_int) -> std::io::Result<Stat> {
    let mut st = Stat {
        st_dev: 0,
        st_ino: 0,
        st_nlink: 0,
        st_mode: 0,
        st_uid: 0,
        st_gid: 0,
        __pad0: 0,
        st_rdev: 0,
        st_size: 0,
        st_blksize: 0,
        st_blocks: 0,
        st_atime: timespec::default(),
        st_mtime: timespec::default(),
        st_ctime: timespec::default(),
        __reserved: [0; 3],
    };
    // SAFETY: valid pointer to a fully sized `Stat`.
    if unsafe { fstat(fd, &mut st) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(st)
}

/// Sleeps for `ns` nanoseconds (busy-free; may oversleep slightly).
pub fn sleep_ns(ns: u64) {
    let ts = timespec { tv_sec: (ns / 1_000_000_000) as time_t, tv_nsec: (ns % 1_000_000_000) as c_long };
    // SAFETY: valid pointers (rmtp may be null).
    unsafe {
        nanosleep(&ts, std::ptr::null_mut());
    }
}

/// The signal that takes a virtual processor out of a halted `KVM_RUN`.
pub const WAKE_SIGNAL: c_int = SIGUSR1;

/// A signal set holding only `sig`. Signal `n` owns bit `n - 1` of the set.
fn signal_set(sig: c_int) -> sigset_t {
    let mut set = [0u64; 16];
    set[((sig - 1) / 64) as usize] = 1u64 << ((sig - 1) % 64);
    set
}

/// Changes which signals the calling thread blocks, as `pthread_sigmask`.
pub fn thread_mask(how: c_int, sig: c_int) -> std::io::Result<()> {
    let set = signal_set(sig);
    // SAFETY: valid pointer to a 128-byte signal set.
    let r = unsafe { pthread_sigmask(how, &set, std::ptr::null_mut()) };
    if r != 0 {
        return Err(std::io::Error::from_raw_os_error(r));
    }
    Ok(())
}

/// Gives `sig` the disposition `handler` (`0` default, `1` ignore) for the
/// whole process; interrupted system calls are restarted.
pub fn set_signal_handler(sig: c_int, handler: extern "C" fn(c_int)) -> std::io::Result<()> {
    let act = SigAction { handler: handler as usize, mask: [0; 16], flags: SA_RESTART, restorer: 0 };
    // SAFETY: valid pointer to a fully sized `SigAction`.
    if unsafe { sigaction(sig, &act, std::ptr::null_mut()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Identifier of the calling thread, for [`thread_signal`].
pub fn thread_id() -> c_ulong {
    // SAFETY: no arguments.
    unsafe { pthread_self() }
}

/// Sends `sig` to the thread `thread` (the wake-up of a halted processor).
pub fn thread_signal(thread: c_ulong, sig: c_int) {
    // SAFETY: a thread identifier obtained from `thread_id`.
    unsafe {
        pthread_kill(thread, sig);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    extern "C" fn note(_sig: c_int) {
        RECEIVED.store(true, Ordering::SeqCst);
    }

    static RECEIVED: AtomicBool = AtomicBool::new(false);

    /// The wake-up mechanism of the virtual processor: the signal is blocked
    /// where it must not interrupt anything, and the handler runs as soon as
    /// the thread allows it.
    #[test]
    fn a_blocked_signal_arrives_when_unblocked() {
        set_signal_handler(WAKE_SIGNAL, note).unwrap();
        RECEIVED.store(false, Ordering::SeqCst);
        thread_mask(SIG_BLOCK, WAKE_SIGNAL).unwrap();
        thread_signal(thread_id(), WAKE_SIGNAL);
        sleep_ns(20_000_000);
        assert!(!RECEIVED.load(Ordering::SeqCst), "a blocked signal stays pending");
        thread_mask(SIG_UNBLOCK, WAKE_SIGNAL).unwrap();
        assert!(RECEIVED.load(Ordering::SeqCst), "the handler ran once unblocked");
        // After that the signal is free to interrupt this thread again.
        RECEIVED.store(false, Ordering::SeqCst);
        thread_signal(thread_id(), WAKE_SIGNAL);
        sleep_ns(20_000_000);
        assert!(RECEIVED.load(Ordering::SeqCst));
    }
}
