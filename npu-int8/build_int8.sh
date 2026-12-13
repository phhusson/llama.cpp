#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
Q2DIR="$DIR/../q2_0-standalone"
LLVM="${LLVM_AIE:-/home/phh/ML/NPU/ironenv/lib/python3.14/site-packages/llvm-aie}"
API="${AIE_API_INCLUDE:-/home/phh/ML/NPU/ironenv/lib/python3.14/site-packages/mlir_aie/include}"
BOOTGEN="${BOOTGEN:-/home/phh/ML/NPU/ironenv/lib/python3.14/site-packages/mlir_aie/bin/bootgen}"
WORK="$DIR/build"
mkdir -p "$WORK"

echo ">>> [0/4] Building generate_int8 (libxaie + cdo_driver) ..."
g++ -O2 -std=c++17 \
    -I"$Q2DIR/build/libxaie/include" -I"$Q2DIR/vendor/bootgen/cdo-driver" \
    "$DIR/generate_int8.cpp" "$Q2DIR/build/cdo_driver.o" \
    -L"$Q2DIR/build/libxaie" -Wl,-rpath,"$Q2DIR/build/libxaie" -lxaiengine \
    -o "$WORK/generate_int8"

echo ">>> [1/4] Compiling 16 AIE2 cores in parallel with Peano llvm-aie ..."
for c in $(seq 0 15); do
    cic=$((c % 4))
    "$LLVM/bin/clang++" -O2 -std=c++20 --target=aie2-none-unknown-elf \
        -D__AIE_API_AIE_ADF_HPP__ \
        -DCORE_INDEX=$c -DCORE_IN_COLUMN=$cic -DCORES_PER_COLUMN=4 \
        -I"$API" \
        -Wl,-T,"$Q2DIR/core.ld" \
        -Wl,-Map,"$WORK/core${c}.map" \
        "$DIR/kernel_int8.cpp" "$Q2DIR/device_fence.cpp" \
        -o "$WORK/core${c}.elf" &
done
wait

echo ">>> Auditing all 16 core ELFs (zero .data, identical completion_flag=0x71000 & buf_c) ..."
DONE_ADDR=$("$LLVM/bin/llvm-readelf" -sW "$WORK/core0.elf" | awk '$8 == "completion_flag" { print $2 }')
BUFC_ADDR=$("$LLVM/bin/llvm-readelf" -sW "$WORK/core0.elf" | awk '$8 == "buf_c" { print $2 }')
for c in $(seq 0 15); do
    if "$LLVM/bin/llvm-readelf" -SW "$WORK/core${c}.elf" | grep -qE "\.data\s+PROGBITS"; then
        echo "ERROR: core${c}.elf has non-empty .data section!" >&2
        exit 1
    fi
    da=$("$LLVM/bin/llvm-readelf" -sW "$WORK/core${c}.elf" | awk '$8 == "completion_flag" { print $2 }')
    ba=$("$LLVM/bin/llvm-readelf" -sW "$WORK/core${c}.elf" | awk '$8 == "buf_c" { print $2 }')
    if [[ "$da" != "00071000" || "$ba" != "$BUFC_ADDR" ]]; then
        echo "ERROR: core${c}.elf mismatch: completion_flag=$da (expected 00071000), buf_c=$ba (expected $BUFC_ADDR)" >&2
        exit 1
    fi
done
DONE_OFF=$(printf "0x%x" $((0x$DONE_ADDR - 0x70000)))
BUFC_OFF=$(printf "0x%x" $((0x$BUFC_ADDR - 0x70000)))
echo "    ALL 16 CORES VERIFIED: .data=0, completion_flag=$DONE_OFF, buf_c=$BUFC_OFF"

echo ">>> [2/4] Generating CDO + dispatch.bin (4 cols x 4 cores + MemTile A-cache + B multicast) ..."
"$WORK/generate_int8" "$WORK" "$BUFC_OFF" "$DONE_OFF"

echo ">>> [3/4] Running bootgen -> image.pdi ..."
cat > "$WORK/image.bif" <<EOF
all:
{
 id_code=0x14ca8093
 extended_id_code=0x01
 image { name=aie_image, id=0x1c000000
 { type=cdo file=$WORK/config.cdo }
 }
}
EOF
"$BOOTGEN" -arch versal -image "$WORK/image.bif" -o "$WORK/image.pdi" -w > "$WORK/bootgen.log"

echo ">>> [4/4] Packaging npu_int8_gemm.xclbin via xclbinutil ..."
cat > "$WORK/memory.json" <<'EOF'
{
  "mem_topology": {
    "m_count": "2",
    "m_mem_data": [
      { "m_type": "MEM_DRAM", "m_used": "1", "m_sizeKB": "0x10000", "m_tag": "HOST", "m_base_address": "0x4000000" },
      { "m_type": "MEM_DRAM", "m_used": "1", "m_sizeKB": "0xc000",  "m_tag": "SRAM", "m_base_address": "0x4000000" }
    ]
  }
}
EOF

cat > "$WORK/kernels.json" <<'EOF'
{
  "ps-kernels": {
    "kernels": [
      {
        "name": "int8_gemm",
        "type": "dpu",
        "extended-data": { "subtype": "DPU", "functional": "0", "dpu_kernel_id": "0x901" },
        "arguments": [
          { "name": "opcode",            "address-qualifier": "SCALAR", "type": "uint32_t", "offset": "0x0" },
          { "name": "instructions",      "memory-connection": "SRAM",   "address-qualifier": "GLOBAL", "type": "char *", "offset": "0x8" },
          { "name": "instruction_bytes", "address-qualifier": "SCALAR", "type": "uint32_t", "offset": "0x10" },
          { "name": "A",                 "memory-connection": "HOST",   "address-qualifier": "GLOBAL", "type": "char *", "offset": "0x14" },
          { "name": "B",                 "memory-connection": "HOST",   "address-qualifier": "GLOBAL", "type": "char *", "offset": "0x1c" },
          { "name": "C",                 "memory-connection": "HOST",   "address-qualifier": "GLOBAL", "type": "char *", "offset": "0x24" },
          { "name": "params",            "memory-connection": "HOST",   "address-qualifier": "GLOBAL", "type": "char *", "offset": "0x2c" }
        ],
        "instances": [ { "name": "int8_gemm" } ]
      }
    ]
  }
}
EOF

cat > "$WORK/partition.json" <<EOF
{
  "aie_partition": {
    "name": "int8_gemm",
    "operations_per_cycle": "4096",
    "inference_fingerprint": "23425",
    "pre_post_fingerprint": "12347",
    "partition": { "column_width": 4, "start_columns": [1] },
    "PDIs": [
      {
        "uuid": "00000000-0000-0000-0000-000000009903",
        "file_name": "$WORK/image.pdi",
        "cdo_groups": [
          { "name": "DPU", "type": "PRIMARY", "pdi_id": "0x01", "dpu_kernel_ids": ["0x901"], "pre_cdo_groups": ["0xC1"] }
        ]
      }
    ]
  }
}
EOF

xclbinutil \
    --add-section "MEM_TOPOLOGY:JSON:$WORK/memory.json" \
    --add-kernel "$WORK/kernels.json" \
    --add-section "AIE_PARTITION:JSON:$WORK/partition.json" \
    --force --output "$DIR/npu_int8_gemm.xclbin" > "$WORK/xclbinutil.log"
cp "$WORK/dispatch.bin" "$DIR/npu_int8_gemm.bin"

echo ">>> Building bench_int8 host runner ..."
g++ -O3 -std=c++17 "$DIR/bench_int8.cpp" -I/usr/include/xrt -lxrt_coreutil -o "$DIR/bench_int8"
echo ">>> DONE: $DIR/npu_int8_gemm.xclbin + $DIR/bench_int8"
