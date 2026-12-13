// Standalone libxaie CDO + dispatch.bin generator for 16-core XDNA1 INT8 GEMM:
//   - 4 independent columns x 4 compute tiles = 16 cores
//   - Port 0: Packet-switched control (pkt 0 -> Shim CTRL, pkt 1 -> MemTile CTRL)
//   - Port 1 (North): 1-to-4 circuit-switched multicast from Shim MM2S ch0 -> Core DMA0 (B/X + params)
//   - Port 2 (North): Shim MM2S ch1 -> MemTile S2MM ch0 (512 KiB A/W cache);
//                     MemTile MM2S ch0 -> packet-switched (pkt 0..3) -> Core DMA1 (A/W tiles)
//   - Ports 1 & 2 (South): Packet-switched Core MM2S ch0 -> Shim S2MM ch0/ch1 (C upload)

#include <xaiengine.h>
extern "C" {
#include <cdo_driver.h>
}
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

extern "C" {
void cdo_Write32(uint64_t, uint32_t);
void cdo_MaskWrite32(uint64_t, uint32_t, uint32_t);
void cdo_BlockWrite32(uint64_t, uint32_t *, uint32_t);
void cdo_MaskPoll(uint64_t, uint32_t, uint32_t, uint32_t);
}

static XAie_DevInst dev;
static void check(AieRC rc) {
    if (rc != XAIE_OK) {
        std::fprintf(stderr, "libxaie error %d\n", rc);
        std::exit(1);
    }
}
static XAie_LocType tile(unsigned c, unsigned r) { return XAie_TileLoc(c, r); }

static void connect(unsigned c, unsigned r, StrmSwPortType src, unsigned sp, StrmSwPortType dst, unsigned dp) {
    check(XAie_StrmConnCctEnable(&dev, tile(c, r), src, sp, dst, dp));
}

static void packet_slave(unsigned c, unsigned r, StrmSwPortType port, unsigned index,
                         unsigned slot, unsigned id, unsigned arbiter, unsigned select) {
    check(XAie_StrmPktSwSlavePortEnable(&dev, tile(c, r), port, index));
    check(XAie_StrmPktSwSlaveSlotEnable(&dev, tile(c, r), port, index, slot,
                                        XAie_PacketInit(id, 0), 31, select, arbiter));
}

static void packet_master(unsigned c, unsigned r, StrmSwPortType port, unsigned index,
                          unsigned arbiter, unsigned select_mask, bool drop = false) {
    check(XAie_StrmPktSwMstrPortEnable(&dev, tile(c, r), port, index,
                                       drop ? XAIE_SS_PKT_DROP_HEADER : XAIE_SS_PKT_DONOT_DROP_HEADER,
                                       arbiter, select_mask));
}

static void core_bd(unsigned c, unsigned r, unsigned id, unsigned addr, unsigned bytes, int lock, bool packet = false) {
    XAie_DmaDesc d;
    check(XAie_DmaDescInit(&dev, &d, tile(c, r)));
    check(XAie_DmaSetAddrLen(&d, addr, bytes));
    if (lock >= 0) check(d.DmaMod->SetLock(&d, XAie_LockInit(0, 0), XAie_LockInit(lock, 1), 0, 0));
    if (r == 0) check(XAie_DmaSetAxi(&d, 0, 16, 0, 0, 0));
    if (packet) check(XAie_DmaSetPkt(&d, XAie_PacketInit(0, 0)));
    check(XAie_DmaEnableBd(&d));
    check(XAie_DmaWriteBd(&dev, &d, tile(c, r), id));
}

static void memtile_bd(unsigned c, unsigned id, unsigned addr_bytes, unsigned bytes, bool packet, unsigned pkt_id) {
    XAie_DmaDesc d;
    check(XAie_DmaDescInit(&dev, &d, tile(c, 1)));
    check(XAie_DmaSetAddrLen(&d, addr_bytes, bytes));
    if (packet) check(XAie_DmaSetPkt(&d, XAie_PacketInit(pkt_id, 0)));
    check(XAie_DmaEnableBd(&d));
    check(XAie_DmaWriteBd(&dev, &d, tile(c, 1), id));
}

static void configure_column(const char * dir, unsigned c, unsigned result_offset) {
    // --- Row 0 (Shim) ---
    // Port 0: Control (circuit-switched to/from MemTile)
    connect(c, 0, NORTH, 0, CTRL, 0);
    connect(c, 0, CTRL, 0, NORTH, 0);

    // Shim MM2S ch0 (SOUTH 3) -> NORTH 1 (1-to-4 B multicast)
    check(XAie_EnableShimDmaToAieStrmPort(&dev, tile(c, 0), 3));
    connect(c, 0, SOUTH, 3, NORTH, 1);

    // Shim MM2S ch1 (SOUTH 7) -> NORTH 2 (DDR -> MemTile S2MM ch0 for A cache)
    check(XAie_EnableShimDmaToAieStrmPort(&dev, tile(c, 0), 7));
    connect(c, 0, SOUTH, 7, NORTH, 2);

    // Shim S2MM ch0 & ch1 (SOUTH 2, SOUTH 3) <- NORTH 1, NORTH 2 (packet-switched C upload)
    for (unsigned ch = 0; ch < 2; ++ch) {
        check(XAie_EnableAieToShimDmaStrmPort(&dev, tile(c, 0), 2 + ch));
        packet_slave(c, 0, NORTH, 1 + ch, 0, 0, ch, 0);
        packet_master(c, 0, SOUTH, 2 + ch, ch, 1u << 0, true);
    }

    // Initialize all 16 Shim BDs cleanly
    for (unsigned b = 0; b < 16; ++b) core_bd(c, 0, b, 0, 4, -1);

    // --- Row 1 (MemTile, 512 KiB SRAM) ---
    // Control southbound: NORTH 0 -> pkt 0 to SOUTH 0 (Shim CTRL), pkt 1 to CTRL 0 (MemTile CTRL)
    packet_slave(c, 1, NORTH, 0, 0, 0, 0, 0); // slot 0: pkt 0 -> mstr sel 0 (SOUTH 0)
    packet_slave(c, 1, NORTH, 0, 1, 1, 0, 1); // slot 1: pkt 1 -> mstr sel 1 (CTRL 0)
    packet_master(c, 1, SOUTH, 0, 0, 1u << 0, false);
    packet_master(c, 1, CTRL,  0, 0, 1u << 1, false);

    // Control northbound (replies): merge SOUTH 0 (Shim) & CTRL 0 (MemTile) -> NORTH 0
    // Replies carry return_id in pkt_id (0..3) -> match with mask 0 (accept any pkt_id)
    check(XAie_StrmPktSwSlavePortEnable(&dev, tile(c, 1), SOUTH, 0));
    check(XAie_StrmPktSwSlaveSlotEnable(&dev, tile(c, 1), SOUTH, 0, 0, XAie_PacketInit(0, 0), 0, 0, 1));
    check(XAie_StrmPktSwSlavePortEnable(&dev, tile(c, 1), CTRL, 0));
    check(XAie_StrmPktSwSlaveSlotEnable(&dev, tile(c, 1), CTRL, 0, 0, XAie_PacketInit(0, 0), 0, 0, 1));
    packet_master(c, 1, NORTH, 0, 1, 1u << 0, false);

    // Northbound Port 1: pass-through Shim MM2S ch0 -> Core rows (1-to-4 B multicast)
    connect(c, 1, SOUTH, 1, NORTH, 1);

    // Northbound Port 2 (Shim -> MemTile): SOUTH 2 (Shim MM2S ch1) -> MemTile DMA S2MM 0
    connect(c, 1, SOUTH, 2, DMA, 0);

    // Northbound Ports 2..5 (MemTile -> Cores 0..3): 4 DEDICATED parallel MM2S channels (zero packet overhead!)
    for (unsigned j = 0; j < 4; ++j) {
        connect(c, 1, DMA, j, NORTH, 2 + j);
    }

    // Southbound Ports 1 & 2: pass-through C upload from cores -> Shim S2MM ch0 & ch1
    connect(c, 1, NORTH, 1, SOUTH, 1);
    connect(c, 1, NORTH, 2, SOUTH, 2);

    // Initialize MemTile BDs:
    //   BD 0: S2MM ch0 (DDR -> MemTile, even ch -> BD < 24)
    //   MM2S ch0 (core 0): BDs 2, 3   (even ch -> BD < 24)
    //   MM2S ch1 (core 1): BDs 24, 25 (odd  ch -> BD >= 24)
    //   MM2S ch2 (core 2): BDs 4, 5   (even ch -> BD < 24)
    //   MM2S ch3 (core 3): BDs 26, 27 (odd  ch -> BD >= 24)
    // Own MemTile SRAM starts at DMA byte address 0x80000 (0x0 is West neighbor).
    memtile_bd(c, 0, 0x80000u, 64, false, 0);
    const unsigned mm2s_bds[4][2] = { {2, 3}, {24, 25}, {4, 5}, {26, 27} };
    for (unsigned j = 0; j < 4; ++j) {
        for (unsigned bank = 0; bank < 2; ++bank) {
            memtile_bd(c, mm2s_bds[j][bank], 0x80000u, 64, false, 0);
        }
    }

    // --- Rows 2..5 (4 Compute Tiles) ---
    for (unsigned j = 0; j < 4; ++j) {
        unsigned row = 2 + j;

        // Port 0 Southbound (control requests): accept any pkt_id (0 or 1!) with mask 0
        check(XAie_StrmPktSwSlavePortEnable(&dev, tile(c, row), CORE, 0));
        check(XAie_StrmPktSwSlaveSlotEnable(&dev, tile(c, row), CORE, 0, 0, XAie_PacketInit(0, 0), 0, 0, 0));
        if (j < 3) {
            check(XAie_StrmPktSwSlavePortEnable(&dev, tile(c, row), NORTH, 0));
            check(XAie_StrmPktSwSlaveSlotEnable(&dev, tile(c, row), NORTH, 0, 0, XAie_PacketInit(0, 0), 0, 0, 0));
        }
        packet_master(c, row, SOUTH, 0, 0, 1u << 0, false);

        // Port 0 Northbound (control replies): pkt_id == j -> CORE 0, pkt_id > j -> NORTH 0
        for (unsigned target = j; target < 4; ++target) {
            packet_slave(c, row, SOUTH, 0, target, target, 1, target == j ? 0 : 1);
        }
        packet_master(c, row, CORE, 0, 1, 1u << 0, false);
        if (j < 3) packet_master(c, row, NORTH, 0, 1, 1u << 1, false);

        // Port 1 Northbound: 1-to-4 CIRCUIT-SWITCHED MULTICAST (SOUTH 1 -> DMA 0 AND NORTH 1!)
        connect(c, row, SOUTH, 1, DMA, 0);
        if (j < 3) connect(c, row, SOUTH, 1, NORTH, 1);

        // Ports 2..5 Northbound: Dedicated circuit-switched MemTile A tile per core (4x bandwidth!)
        connect(c, row, SOUTH, 2 + j, DMA, 1);
        for (unsigned target = j + 1; target < 4; ++target) {
            connect(c, row, SOUTH, 2 + target, NORTH, 2 + target);
        }

        // Ports 1 & 2 Southbound (C upload: cores 0,1 -> port 1; cores 2,3 -> port 2)
        for (unsigned ch = j / 2; ch < 2; ++ch) {
            unsigned port = 1 + ch;
            bool local = (ch == j / 2);
            bool above = (2 * ch + 1 > j);
            if (local) packet_slave(c, row, DMA, 0, 0, 0, 4 + ch, 0);
            if (above) packet_slave(c, row, NORTH, port, 0, 0, 4 + ch, 0);
            packet_master(c, row, SOUTH, port, 4 + ch, 1u << 0, false);
        }

        check(XAie_CoreReset(&dev, tile(c, row)));
        std::string elf = std::string(dir) + "/core" + std::to_string(c * 4 + j) + ".elf";
        check(XAie_LoadElf(&dev, tile(c, row), elf.c_str(), false));
        check(XAie_CoreUnreset(&dev, tile(c, row)));
        check(XAie_CoreProcessorBusEnable(&dev, tile(c, row)));
        for (unsigned l : {0u, 1u, 3u, 15u}) check(XAie_LockSetValue(&dev, tile(c, row), XAie_LockInit(l, 0)));
        if (j % 2 == 0) check(XAie_LockSetValue(&dev, tile(c, row), XAie_LockInit(2, 1)));

        // Core BDs:
        //   BD 0 -> S2MM ch0 (B multicast), releases lock 0 (48)
        //   BD 1 -> MM2S ch0 (C upload),    releases lock 1 (49), packet=true
        //   BD 2 -> S2MM ch1 (A from MemTile), releases lock 3 (51)
        core_bd(c, row, 0, 0x4000, 4, 0, false);
        core_bd(c, row, 1, result_offset, 4, 1, true);
        core_bd(c, row, 2, 0x4000, 4, 3, false);

        check(XAie_CoreEnable(&dev, tile(c, row)));
    }
}

static void save_txn(const char * path, bool cdo) {
    unsigned char * data = XAie_ExportSerializedTransaction(&dev, 1, 0);
    if (!data) std::exit(1);
    XAie_TxnHeader h;
    std::memcpy(&h, data, sizeof(h));
    if (!cdo) {
        FILE * f = std::fopen(path, "wb");
        if (!f) std::exit(1);
        std::fwrite(data, 1, h.TxnSize, f);
        std::fclose(f);
    } else {
        setEndianness(Little_Endian);
        startCDOFileStream(path);
        FileHeader();
        unsigned pos = sizeof(h);
        for (unsigned i = 0; i < h.NumOps; ++i) {
            unsigned op = data[pos];
            if (op == XAIE_IO_WRITE) {
                XAie_Write32Hdr x; std::memcpy(&x, data + pos, sizeof(x));
                cdo_Write32(dev.BaseAddr + x.RegOff, x.Value); pos += x.Size;
            } else if (op == XAIE_IO_BLOCKWRITE) {
                XAie_BlockWrite32Hdr x; std::memcpy(&x, data + pos, sizeof(x));
                cdo_BlockWrite32(dev.BaseAddr + x.RegOff, (uint32_t *)(data + pos + sizeof(x)), (x.Size - sizeof(x)) / 4);
                pos += x.Size;
            } else if (op == XAIE_IO_MASKWRITE || op == XAIE_IO_MASKPOLL) {
                XAie_MaskWrite32Hdr x; std::memcpy(&x, data + pos, sizeof(x));
                if (op == XAIE_IO_MASKWRITE) cdo_MaskWrite32(dev.BaseAddr + x.RegOff, x.Mask, x.Value);
                else cdo_MaskPoll(dev.BaseAddr + x.RegOff, x.Mask, x.Value, 1000);
                pos += x.Size;
            } else {
                std::fprintf(stderr, "unsupported CDO opcode %u\n", op);
                std::exit(1);
            }
        }
        configureHeader();
        endCurrentCDOFileStream();
    }
    std::free(data);
    check(XAie_ClearTransaction(&dev));
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: generate_int8 <dir> <result_off_hex> <done_off_hex>\n");
        return 2;
    }
    const char * dir = argv[1];
    unsigned result_offset = std::strtoul(argv[2], nullptr, 0);
    unsigned done_offset   = std::strtoul(argv[3], nullptr, 0);
    const unsigned cols = 4;

    XAie_Config cfg = {};
    cfg.AieGen = XAIE_DEV_GEN_AIE2IPU;
    cfg.BaseAddr = 0x40000000;
    cfg.ColShift = 25;
    cfg.RowShift = 20;
    cfg.NumRows = 6;
    cfg.NumCols = 5;
    cfg.ShimRowNum = 0;
    cfg.MemTileRowStart = 1;
    cfg.MemTileNumRows = 1;
    cfg.AieTileRowStart = 2;
    cfg.AieTileNumRows = 4;

    check(XAie_SetupPartitionConfig(&dev, 0, 1, cols));
    check(XAie_CfgInitialize(&dev, &cfg));
    check(XAie_StartTransaction(&dev, XAIE_TRANSACTION_DISABLE_AUTO_FLUSH));

    for (unsigned c = 0; c < cols; ++c) {
        configure_column(dir, c, result_offset);
    }
    save_txn((std::string(dir) + "/config.cdo").c_str(), true);

    check(XAie_StartTransaction(&dev, XAIE_TRANSACTION_DISABLE_AUTO_FLUSH));
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned b = 0; b < 4; ++b) {
            check(XAie_Txn_DdrAddressPatch(&dev, (uint64_t(c) << 25) + 0x1d004 + 32 * b, b, 0));
        }
        for (unsigned j = 0; j < 4; ++j) {
            check(XAie_DataMemWrWord(&dev, tile(c, 2 + j), done_offset, 0));
            check(XAie_LockSetValue(&dev, tile(c, 2 + j), XAie_LockInit(15, 1)));
        }
    }
    for (unsigned c = 0; c < cols; ++c) {
        for (unsigned j = 0; j < 4; ++j) {
            check(XAie_Txn_MaskPoll(&dev, (uint64_t(c) << 25) + ((2u + j) << 20) + done_offset, 1, 1, 0xffffffff));
        }
    }
    save_txn((std::string(dir) + "/dispatch.bin").c_str(), false);
    check(XAie_Finish(&dev));
    return 0;
}
