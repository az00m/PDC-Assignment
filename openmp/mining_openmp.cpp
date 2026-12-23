
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <climits>
#include <algorithm>
#include <omp.h>
#include <openssl/sha.h>

using namespace std;

const string HEADER = "PDC2026-PARALLEL-MINING";
const uint64_t MAX_NONCE = UINT32_MAX;
const uint64_t BATCH_SIZE = 4096;

bool checkDifficulty(
    const unsigned char digest[SHA256_DIGEST_LENGTH],
    int difficulty
) {
    int fullBytes = difficulty / 8;
    int remainingBits = difficulty % 8;

    for (int i = 0; i < fullBytes; i++) {
        if (digest[i] != 0)
            return false;
    }

    if (remainingBits > 0) {
        unsigned char mask = 0xFF << (8 - remainingBits);

        if ((digest[fullBytes] & mask) != 0)
            return false;
    }

    return true;
}

void calculateHash(
    uint32_t nonce,
    unsigned char digest[SHA256_DIGEST_LENGTH]
) {
    char nonceHex[9];
    snprintf(nonceHex, sizeof(nonceHex), "%08x", nonce);

    string message = HEADER + string(nonceHex);

    SHA256(
        reinterpret_cast<const unsigned char*>(message.c_str()),
        message.size(),
        digest
    );
}

string digestToHex(
    const unsigned char digest[SHA256_DIGEST_LENGTH]
) {
    stringstream ss;

    for (int i = 0; i < SHA256_DIGEST_LENGTH; i++) {
        ss << hex << setw(2) << setfill('0')
           << (int)digest[i];
    }

    return ss.str();
}

void printResult(
    string mode,
    int difficulty,
    int threads,
    string schedule,
    uint64_t attempts,
    uint64_t nonce,
    double elapsed,
    string workload = ""
) {
    cout << "\n===== OPENMP CPU MINER =====\n";
    cout << "Mode: " << mode << "\n";

    if (!workload.empty())
        cout << "Workload: " << workload << "\n";

    cout << "Difficulty: " << difficulty << " bits\n";
    cout << "Threads: " << threads << "\n";
    cout << "Schedule: " << schedule << "\n";
    cout << "Attempts: " << attempts << "\n";

    if (nonce != UINT64_MAX) {
        unsigned char digest[SHA256_DIGEST_LENGTH];
        calculateHash(static_cast<uint32_t>(nonce), digest);

        char nonceHex[9];
        snprintf(
            nonceHex,
            sizeof(nonceHex),
            "%08x",
            static_cast<uint32_t>(nonce)
        );

        cout << "Smallest valid nonce: " << nonce << "\n";
        cout << "Nonce (hex): " << nonceHex << "\n";
        cout << "SHA-256: " << digestToHex(digest) << "\n";
    } else {
        cout << "No valid nonce found in range.\n";
    }

    cout << fixed << setprecision(6);
    cout << "Elapsed time: " << elapsed << " seconds\n";

    if (elapsed > 0)
        cout << "Hash rate: "
             << attempts / elapsed
             << " hashes/second\n";
}

bool configureSchedule(string schedule) {
    if (schedule == "static") {
        omp_set_schedule(omp_sched_static, 256);
        return true;
    }

    if (schedule == "dynamic") {
        omp_set_schedule(omp_sched_dynamic, 256);
        return true;
    }

    return false;
}

int main(int argc, char* argv[]) {

    if (argc < 5) {
        cout << "Usage:\n";
        cout << "./mining_openmp mine <difficulty> <threads> <static|dynamic>\n";
        cout << "./mining_openmp fixed <difficulty> <exponent> <threads> <static|dynamic>\n";
        return 1;
    }

    string mode = argv[1];
    int difficulty = stoi(argv[2]);

    if (difficulty != 16 && difficulty != 18 &&
        difficulty != 20 && difficulty != 22) {
        cerr << "Invalid difficulty.\n";
        return 1;
    }

    omp_set_dynamic(0);

    int threads;
    string schedule;

    uint64_t smallestNonce = UINT64_MAX;
    uint64_t totalAttempts = 0;

    if (mode == "mine") {

        threads = stoi(argv[3]);
        schedule = argv[4];

        if (threads < 1 || !configureSchedule(schedule)) {
            cerr << "Invalid thread count or schedule.\n";
            return 1;
        }

        omp_set_num_threads(threads);

        auto start = chrono::steady_clock::now();

        // Process candidates in small consecutive batches.
        // Each batch is completely checked before moving on.
        // Therefore, the first batch containing a solution
        // contains the globally smallest valid nonce.

        for (uint64_t batchStart = 0;
             batchStart <= MAX_NONCE;
             batchStart += BATCH_SIZE) {

            uint64_t batchEnd = min(
                batchStart + BATCH_SIZE - 1,
                MAX_NONCE
            );

            uint64_t batchBest = UINT64_MAX;
            uint64_t batchAttempts = 0;

            #pragma omp parallel for schedule(runtime) \
                reduction(min:batchBest) \
                reduction(+:batchAttempts)

            for (long long n = (long long)batchStart;
                 n <= (long long)batchEnd;
                 n++) {

                unsigned char digest[SHA256_DIGEST_LENGTH];

                calculateHash(static_cast<uint32_t>(n), digest);
                batchAttempts++;

                if (checkDifficulty(digest, difficulty)) {
                    batchBest = min(batchBest, (uint64_t)n);
                }
            }

            totalAttempts += batchAttempts;

            if (batchBest != UINT64_MAX) {
                smallestNonce = batchBest;
                break;
            }
        }

        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double>(end - start).count();

        printResult(
            "Mining",
            difficulty,
            threads,
            schedule,
            totalAttempts,
            smallestNonce,
            elapsed
        );

    } else if (mode == "fixed") {

        if (argc < 6) {
            cerr << "Fixed mode requires exponent, threads and schedule.\n";
            return 1;
        }

        int exponent = stoi(argv[3]);
        threads = stoi(argv[4]);
        schedule = argv[5];

        if (exponent != 18 && exponent != 20 &&
            exponent != 22 && exponent != 24) {
            cerr << "Exponent must be 18, 20, 22 or 24.\n";
            return 1;
        }

        if (threads < 1 || !configureSchedule(schedule)) {
            cerr << "Invalid thread count or schedule.\n";
            return 1;
        }

        omp_set_num_threads(threads);

        uint64_t candidateCount = 1ULL << exponent;

        uint64_t fixedBest = UINT64_MAX;
        uint64_t fixedAttempts = 0;

        auto start = chrono::steady_clock::now();

        // Fixed workload: every candidate is hashed exactly once.
        // No early termination is allowed.

        #pragma omp parallel for schedule(runtime) \
            reduction(min:fixedBest) \
            reduction(+:fixedAttempts)

        for (long long n = 0;
             n < (long long)candidateCount;
             n++) {

            unsigned char digest[SHA256_DIGEST_LENGTH];

            calculateHash(static_cast<uint32_t>(n), digest);
            fixedAttempts++;

            if (checkDifficulty(digest, difficulty)) {
                fixedBest = min(fixedBest, (uint64_t)n);
            }
        }

        auto end = chrono::steady_clock::now();

        double elapsed =
            chrono::duration<double>(end - start).count();

        if (fixedAttempts != candidateCount) {
            cerr << "ERROR: Candidate count mismatch.\n";
            return 1;
        }

        printResult(
            "Fixed workload",
            difficulty,
            threads,
            schedule,
            fixedAttempts,
            fixedBest,
            elapsed,
            "FW-" + to_string(exponent)
        );

    } else {
        cerr << "Mode must be mine or fixed.\n";
        return 1;
    }

    return 0;
}
