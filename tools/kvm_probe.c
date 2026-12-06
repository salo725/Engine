/* A smallest reference program for the KVM interface, written directly
   against the kernel header. Continuous integration runs it before the engine,
   so that a failure can be told apart: either the runner's /dev/kvm does not
   accept the requests a virtual machine needs, or the engine sends them
   differently.

   Usage: cc -o kvm_probe tools/kvm_probe.c && ./kvm_probe
   Each line names one request and what the kernel answered. */

#include <errno.h>
#include <linux/kvm.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>

#define STEP(name, expression)                                              \
    do {                                                                    \
        long _r = (expression);                                             \
        if (_r < 0) {                                                       \
            printf("%-28s failed: %s\n", name, strerror(errno));            \
            return 1;                                                       \
        }                                                                   \
        printf("%-28s ok (%ld)\n", name, _r);                               \
    } while (0)

int main(void)
{
    int kvm = open("/dev/kvm", O_RDWR | O_CLOEXEC);
    if (kvm < 0) {
        printf("open /dev/kvm failed: %s\n", strerror(errno));
        return 1;
    }
    STEP("KVM_GET_API_VERSION", ioctl(kvm, KVM_GET_API_VERSION, 0));
    long run_size = ioctl(kvm, KVM_GET_VCPU_MMAP_SIZE, 0);
    STEP("KVM_GET_VCPU_MMAP_SIZE", run_size);

    int vm = ioctl(kvm, KVM_CREATE_VM, 0);
    STEP("KVM_CREATE_VM", vm);

    /* One mebibyte of guest memory at guest address 0. */
    const uint64_t len = 1UL << 20;
    uint8_t *ram = mmap(NULL, len, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ram == MAP_FAILED) {
        printf("mmap failed: %s\n", strerror(errno));
        return 1;
    }
    struct kvm_userspace_memory_region region;
    memset(&region, 0, sizeof(region));
    region.slot = 0;
    region.guest_phys_addr = 0;
    region.memory_size = len;
    region.userspace_addr = (uint64_t)(uintptr_t)ram;
    STEP("KVM_SET_USER_MEMORY_REGION", ioctl(vm, KVM_SET_USER_MEMORY_REGION, &region));

    STEP("KVM_CREATE_IRQCHIP", ioctl(vm, KVM_CREATE_IRQCHIP, 0));

    struct kvm_pit_config pit;
    memset(&pit, 0, sizeof(pit));
    pit.flags = KVM_PIT_SPEAKER_DUMMY;
    STEP("KVM_CREATE_PIT2", ioctl(vm, KVM_CREATE_PIT2, &pit));

    int vcpu = ioctl(vm, KVM_CREATE_VCPU, 0);
    STEP("KVM_CREATE_VCPU", vcpu);

    struct kvm_run *run = mmap(NULL, (size_t)run_size, PROT_READ | PROT_WRITE,
                               MAP_SHARED, vcpu, 0);
    if (run == MAP_FAILED) {
        printf("mmap of the run area failed: %s\n", strerror(errno));
        return 1;
    }
    printf("%-28s ok\n", "mmap run area");

    /* The kernel accepts up to 80 entries (KVM_MAX_CPUID_ENTRIES); the
       header ends the structure with a flexible array. */
    const __u32 leaves = 80;
    struct kvm_cpuid2 *cpuid = calloc(1, sizeof(*cpuid) + leaves * sizeof(struct kvm_cpuid_entry2));
    cpuid->nent = leaves;
    /* A request to the driver itself, not to the virtual machine. */
    STEP("KVM_GET_SUPPORTED_CPUID", ioctl(kvm, KVM_GET_SUPPORTED_CPUID, cpuid));
    STEP("KVM_SET_CPUID2", ioctl(vcpu, KVM_SET_CPUID2, cpuid));

    /* 64-bit protected mode, no paging: segments only, so that the first
       instruction of the guest is reached. */
    struct kvm_sregs sregs;
    STEP("KVM_GET_SREGS", ioctl(vcpu, KVM_GET_SREGS, &sregs));
    memset(&sregs.cs, 0, sizeof(sregs.cs));
    sregs.cs.limit = 0xffffffffu;
    sregs.cs.selector = 0;
    sregs.cs.type = 11;      /* code, execute/read, accessed */
    sregs.cs.present = 1;
    sregs.cs.s = 1;
    sregs.cs.g = 1;
    sregs.cs.db = 1;
    STEP("KVM_SET_SREGS", ioctl(vcpu, KVM_SET_SREGS, &sregs));

    /* The guest writes 0x5a to port 0x3f8, then halts. */
    static const uint8_t code[] = {
        0x66, 0xba, 0xf8, 0x03, /* mov dx, 0x3f8 (the port must go through dx) */
        0xb0, 0x5a,             /* mov al, 0x5a */
        0xee,                   /* out dx, al */
        0xf4,                   /* hlt */
    };
    memcpy(ram, code, sizeof(code));

    struct kvm_regs regs;
    memset(&regs, 0, sizeof(regs));
    regs.rip = 0;
    regs.rflags = 2;
    STEP("KVM_SET_REGS", ioctl(vcpu, KVM_SET_REGS, &regs));

    long r = ioctl(vcpu, KVM_RUN, 0);
    if (r < 0) {
        printf("%-28s failed: %s\n", "KVM_RUN", strerror(errno));
        return 1;
    }
    printf("%-28s exit reason %d", "KVM_RUN", run->exit_reason);
    if (run->exit_reason == KVM_EXIT_IO) {
        printf(" (port I/O: direction %s, size %u, port %#x, count %u, data offset %#llx)\n",
               run->io.direction == KVM_EXIT_IO_OUT ? "out" : "in",
               run->io.size, run->io.port, run->io.count, run->io.data_offset);
        int ok = run->io.direction == KVM_EXIT_IO_OUT && run->io.port == 0x3f8 &&
                 run->io.size == 1 && run->io.count == 1 &&
                 *(uint8_t *)((uint8_t *)run + run->io.data_offset) == 0x5a;
        printf("kvm probe: %s\n", ok ? "the guest ran its first instructions"
                                     : "the guest's port access was not what was expected");
        return ok ? 0 : 1;
    }
    printf("\n");
    if (run->exit_reason == KVM_EXIT_HLT) {
        printf("kvm probe: the guest halted\n");
        return 0;
    }
    if (run->exit_reason == KVM_EXIT_FAIL_ENTRY)
        printf("kvm probe: entry failed (%#llx)\n",
               (unsigned long long)run->fail_entry.hardware_entry_failure_reason);
    if (run->exit_reason == KVM_EXIT_INTERNAL_ERROR)
        printf("kvm probe: internal error %u\n", run->internal.suberror);
    return 1;
}
