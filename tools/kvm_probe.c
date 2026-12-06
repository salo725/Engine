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


/* A 64-bit entry state like the one the engine gives a Linux kernel: long
   mode with paging, page tables built here in guest memory, a flat code
   segment at 0x10 and data segments at 0x18. The flags add the pieces whose
   effect is to be told apart. Returns 0 when the kernel ran the guest. */
static int try_long_mode(int vm, int vcpu, struct kvm_run *run, uint8_t *ram,
                         int odd_tr, int odd_apic, int odd_ldt)
{
    (void)vm;
    struct kvm_sregs sregs;
    if (ioctl(vcpu, KVM_GET_SREGS, &sregs) < 0) {
        printf("KVM_GET_SREGS failed: %s\n", strerror(errno));
        return 1;
    }
    /* Page tables: a level 4 table at 0x1000, a directory pointer table at
       0x2000 and a page directory at 0x3000 with 2 MiB pages. */
    uint64_t *pml4 = (uint64_t *)(ram + 0x1000);
    uint64_t *pdpt = (uint64_t *)(ram + 0x2000);
    uint64_t *pd = (uint64_t *)(ram + 0x3000);
    memset(pml4, 0, 4096);
    pml4[0] = 0x2000 | 3;
    memset(pdpt, 0, 4096);
    pdpt[0] = 0x3000 | 3;
    for (int i = 0; i < 512; i++)
        pd[i] = ((uint64_t)i << 21) | 0x83;
    /* A global descriptor table at 0x8000: nothing, 64-bit code, data. */
    uint64_t *gdt = (uint64_t *)(ram + 0x8000);
    gdt[0] = 0;
    gdt[1] = 0x00af9b000000ffff; /* code: present, long */
    gdt[2] = 0x00cf93000000ffff; /* data: present, write */

    memset(&sregs.cs, 0, sizeof(sregs.cs));
    sregs.cs.selector = 0x10;
    sregs.cs.type = 11;
    sregs.cs.present = 1;
    sregs.cs.s = 1;
    sregs.cs.l = 1;
    sregs.cs.g = 1;
    sregs.cs.limit = 0xffffffffu;
    for (int i = 0; i < 4; i++) {
        struct kvm_segment *seg = i == 0 ? &sregs.ds : i == 1 ? &sregs.es : i == 2 ? &sregs.fs : &sregs.ss;
        memset(seg, 0, sizeof(*seg));
        seg->selector = 0x18;
        seg->type = 3;
        seg->present = 1;
        seg->s = 1;
        seg->g = 1;
        seg->db = 1;
        seg->limit = 0xffffffffu;
    }
    sregs.gdt.base = 0x8000;
    sregs.gdt.limit = 23;
    sregs.cr3 = 0x1000;
    sregs.cr4 = (1UL << 5) | (1UL << 7) | (1UL << 9) | (1UL << 10);
    sregs.efer = (1UL << 0) | (1UL << 8) | (1UL << 10);
    sregs.cr0 = 1UL << 0 | 1UL << 1 | 1UL << 4 | 1UL << 5 | 1UL << 16 | 1UL << 18 | 1UL << 31;
    if (odd_tr) {
        memset(&sregs.tr, 0, sizeof(sregs.tr));
        sregs.tr.limit = 0xffff;
        sregs.tr.type = 11;
        sregs.tr.present = 1;
        sregs.tr.db = 1;
    }
    if (odd_apic)
        sregs.apic_base = 0xfee00900;
    if (odd_ldt) {
        memset(&sregs.ldt, 0, sizeof(sregs.ldt));
        sregs.ldt.unusable = 1;
    }
    if (ioctl(vcpu, KVM_SET_SREGS, &sregs) < 0) {
        printf("KVM_SET_SREGS (long mode) failed: %s\n", strerror(errno));
        return 1;
    }
    static const uint8_t code[] = {
        0x66, 0xba, 0xf8, 0x03, /* mov dx, 0x3f8 */
        0xb0, 0x5a,             /* mov al, 0x5a */
        0xee,                   /* out dx, al */
        0xf4,                   /* hlt */
    };
    memcpy(ram, code, sizeof(code));
    struct kvm_regs regs;
    memset(&regs, 0, sizeof(regs));
    regs.rflags = 2;
    if (ioctl(vcpu, KVM_SET_REGS, &regs) < 0) {
        printf("KVM_SET_REGS (long mode) failed: %s\n", strerror(errno));
        return 1;
    }
    long r = ioctl(vcpu, KVM_RUN, 0);
    if (r < 0) {
        printf("long mode (tr %d, apic %d, ldt %d): KVM_RUN failed: %s\n",
               odd_tr, odd_apic, odd_ldt, strerror(errno));
        return 1;
    }
    int ok = run->exit_reason == KVM_EXIT_IO && run->io.direction == KVM_EXIT_IO_OUT &&
             run->io.port == 0x3f8 && run->io.size == 1 &&
             *(uint8_t *)((uint8_t *)run + run->io.data_offset) == 0x5a;
    printf("long mode (tr %d, apic %d, ldt %d): exit reason %d, port write %s\n",
           odd_tr, odd_apic, odd_ldt, run->exit_reason, ok ? "seen" : "not seen");
    return ok ? 0 : 1;
}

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
        /* The 64-bit entry state of the engine, built up piece by piece. The
           vCPU already ran once, so start from a fresh one for each variant. */
        int bad = ok ? 0 : 1;
        for (int variant = 0; variant < 4; variant++) {
            int fresh = ioctl(vm, KVM_CREATE_VCPU, 10 + variant);
            if (fresh < 0) {
                printf("KVM_CREATE_VCPU (%d) failed: %s\n", 10 + variant, strerror(errno));
                return 1;
            }
            struct kvm_run *fresh_run = mmap(NULL, (size_t)run_size, PROT_READ | PROT_WRITE,
                                             MAP_SHARED, fresh, 0);
            if (fresh_run == MAP_FAILED) {
                printf("mmap of the run area failed: %s\n", strerror(errno));
                return 1;
            }
            /* A processor other than the first waits for a start signal when
               it is created; it is declared runnable here so that it runs. */
            struct kvm_mp_state mp = { KVM_MP_STATE_RUNNABLE };
            if (ioctl(fresh, KVM_SET_MP_STATE, &mp) < 0) {
                printf("KVM_SET_MP_STATE (%d) failed: %s\n", 10 + variant, strerror(errno));
                return 1;
            }
            struct kvm_cpuid2 *fresh_cpuid = calloc(1, sizeof(*fresh_cpuid) + 80 * sizeof(struct kvm_cpuid_entry2));
            fresh_cpuid->nent = 80;
            if (ioctl(kvm, KVM_GET_SUPPORTED_CPUID, fresh_cpuid) == 0)
                ioctl(fresh, KVM_SET_CPUID2, fresh_cpuid);
            int flags[4][3] = { {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1} };
            int r = try_long_mode(vm, fresh, fresh_run, ram, flags[variant][0], flags[variant][1], flags[variant][2]);
            if (r)
                bad = 1;
            close(fresh);
        }
        return bad;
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
