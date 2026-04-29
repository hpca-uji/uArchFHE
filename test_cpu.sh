#!/bin/bash

# Configuration
REP=${1:-10}
THREADS=${2:-16}
LIB="uArchFHE-CKKS"
ARCH=$3

echo "[*] Running binary $REP times using $THREADS threads..."
rm -f runs.log parsed_data.log results.csv

cargo build --release

# Run program
for i in $(seq 1 "$REP"); do
    echo "Run $i"
    # Added RAYON_NUM_THREADS so the Rust binary actually uses the thread count
    RAYON_NUM_THREADS=$THREADS ./target/release/basic-ckks-operations >> runs.log 2>&1
done

# Extract timing lines AND metrics lines
grep -E "time:|metrics:" runs.log > parsed_data.log

# CSV header - Updated to include lib, arch, and threads
echo "run,lib,arch,threads,context_ms,keygen_ms,encryption_ms,sum_ms,sub_ms,mult_ms,reli_ms,decryption_ms,add_mae,sub_mae,mult_mae" > results.csv

run=1

# Initialize standard variables (Compatible with macOS Bash 3.2)
v_ctx=""
v_kgn=""
v_enc=""
v_sum=""
v_sub=""
v_mult=""
v_reli=""
v_dec=""
v_add_mae=""
v_sub_mae=""
v_mult_mae=""

convert_to_ms() {
    local raw="$1"

    # Remove colons, spaces, and normalize Unicode mu
    raw=$(echo "$raw" | tr -d ': ' | sed 's/μs/us/g; s/µs/us/g')

    if [[ -z "$raw" ]]; then
        echo "0"
    elif [[ $raw == *ms ]]; then
        # Already ms, just strip the unit
        echo "${raw%ms}"
    elif [[ $raw == *us ]]; then
        # Microseconds to Milliseconds (divide by 1000)
        num=${raw%us}
        echo "scale=4; $num / 1000" | bc -l
    elif [[ $raw == *s ]]; then
        # Seconds to Milliseconds (multiply by 1000)
        num=${raw%s}
        echo "scale=4; $num * 1000" | bc -l
    else
        echo "$raw"
    fi
}

while read -r line; do
    if [[ "$line" == *"time:"* ]]; then
        # Extract operation name (Context, Keygen, etc.)
        name=$(echo "$line" | awk -F 'time:' '{print $(NF-1)}' | awk '{print $NF}' | tr -d ':')

        # Extract raw value (with ms/µs)
        raw_val=$(echo "$line" | awk -F 'time:' '{print $NF}' | tr -d ' ')
        ms=$(convert_to_ms "$raw_val")

        # Ensure leading zero (e.g., .0045 -> 0.0045) for CSV compatibility
        ms_formatted=$(echo "$ms" | sed 's/^\./0./')

        case "$name" in
            Context)    v_ctx="$ms_formatted" ;;
            Keygen)     v_kgn="$ms_formatted" ;;
            Encryption) v_enc="$ms_formatted" ;;
            Sum)        v_sum="$ms_formatted" ;;
            Sub)        v_sub="$ms_formatted" ;;
            Mult)       v_mult="$ms_formatted" ;;
            Reli)       v_reli="$ms_formatted" ;;
            Decryption) v_dec="$ms_formatted" ;;
        esac

    elif [[ "$line" == *"metrics:"* ]]; then
        # Extract which operation this metric belongs to
        op_name=$(echo "$line" | grep -o 'example_[a-z]*' | sed 's/example_//')

        # Parse the absolute error value
        mae_val=$(echo "$line" | sed -n 's/.*absolute: \([^,]*\).*/\1/p' | tr -d ' }')

        case "$op_name" in
            sum)  v_add_mae="$mae_val" ;;
            sub)  v_sub_mae="$mae_val" ;;
            mult) v_mult_mae="$mae_val" ;;
        esac
    fi

    # When all variables have been populated → write row
    if [[ -n "$v_ctx" && -n "$v_kgn" && -n "$v_enc" && -n "$v_sum" && -n "$v_sub" && -n "$v_mult" && -n "$v_reli" && -n "$v_dec" && -n "$v_add_mae" && -n "$v_sub_mae" && -n "$v_mult_mae" ]]; then

        # Output with the new static and dynamic variables included
        echo "$run,$LIB,$ARCH,$THREADS,$v_ctx,$v_kgn,$v_enc,$v_sum,$v_sub,$v_mult,$v_reli,$v_dec,$v_add_mae,$v_sub_mae,$v_mult_mae" >> results.csv

        run=$((run + 1))

        # Clear the variables for the next run
        v_ctx=""
        v_kgn=""
        v_enc=""
        v_sum=""
        v_sub=""
        v_mult=""
        v_reli=""
        v_dec=""
        v_add_mae=""
        v_sub_mae=""
        v_mult_mae=""
    fi

done < parsed_data.log

echo "[*] Done! Results saved in results.csv (Units in ms)"