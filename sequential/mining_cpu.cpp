
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <openssl/sha.h>

using namespace std;

const string HEADER = "PDC2026-PARALLEL-MINING";

bool checkDifficulty(const unsigned char digest[SHA256_DIGEST_LENGTH],
                     int difficulty) {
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

void calculateHash(uint32_t nonce,
                   unsigned char digest[SHA256_DIGEST_LENGTH]) {
    char nonceHex[9];
    snprintf(nonceHex, sizeof(nonceHex), "%08x", nonce);

    string message = HEADER + string(nonceHex);

    SHA256(
        reinterpret_cast<const unsigned char*>(message.c_str()),
        message.size(),
        digest
    );
}

string digestToHex(const unsigned char digest[SHA256_DIGEST_LENGTH]) {
    stringstream ss;

    for (int i = 0; i < SHA256_DIGEST_LENGTH; i++) {
        ss << hex << setw(2) << setfill('0')
           << (int)digest[i];
    }

    return ss.str();
}

int main(int argc, char* argv[]) {

    if (argc < 3) {
        cout << "Usage:\n";
        cout << "./mining_cpu mine <difficulty>\n";
        cout << "./mining_cpu fixed <difficulty> <exponent>\n";
        return 1;
    }

    string mode = argv[1];
    int difficulty = stoi(argv[2]);

    if (difficulty != 16 && difficulty != 18 &&
        difficulty != 20 && difficulty != 22) {
        cerr << "Invalid difficulty. Use 16, 18, 20 or 22.\n";
        return 1;
    }

    uint64_t attempts = 0;
    uint64_t smallestNonce = UINT64_MAX;
    bool found = false;

    auto start = chrono::steady_clock::now();

    if (mode == "mine") {

        for (uint64_t nonce = 0; nonce <= UINT32_MAX; nonce++) {
            unsigned char digest[SHA256_DIGEST_LENGTH];

            calculateHash(static_cast<uint32_t>(nonce), digest);
            attempts++;

            if (checkDifficulty(digest, difficulty)) {
                smallestNonce = nonce;
                found = true;
                break;
            }
        }

    } else if (mode == "fixed") {

        if (argc < 4) {
            cerr << "Missing workload exponent.\n";
            return 1;
        }

        int exponent = stoi(argv[3]);

        if (exponent != 18 && exponent != 20 &&
            exponent != 22 && exponent != 24) {
            cerr << "Exponent must be 18, 20, 22 or 24.\n";
            return 1;
        }

        uint64_t candidateCount = 1ULL << exponent;

        for (uint64_t nonce = 0; nonce < candidateCount; nonce++) {
            unsigned char digest[SHA256_DIGEST_LENGTH];

            calculateHash(static_cast<uint32_t>(nonce), digest);
            attempts++;

            if (checkDifficulty(digest, difficulty)) {
                if (!found || nonce < smallestNonce) {
                    smallestNonce = nonce;
                    found = true;
                }
            }
        }

        if (attempts != candidateCount) {
            cerr << "ERROR: Candidate count mismatch.\n";
            return 1;
        }

        cout << "Workload: FW-" << exponent << "\n";
        cout << "Candidates: " << candidateCount << "\n";

    } else {
        cerr << "Mode must be mine or fixed.\n";
        return 1;
    }

    auto end = chrono::steady_clock::now();

    double elapsed = chrono::duration<double>(end - start).count();
    double hashRate = attempts / elapsed;

    cout << "\n===== SEQUENTIAL CPU MINER =====\n";
    cout << "Mode: " << mode << "\n";
    cout << "Difficulty: " << difficulty << " bits\n";
    cout << "Attempts: " << attempts << "\n";

    if (found) {
        unsigned char digest[SHA256_DIGEST_LENGTH];
        calculateHash(static_cast<uint32_t>(smallestNonce), digest);

        char nonceHex[9];
        snprintf(nonceHex, sizeof(nonceHex), "%08x",
                 static_cast<uint32_t>(smallestNonce));

        cout << "Smallest valid nonce: " << smallestNonce << "\n";
        cout << "Nonce (hex): " << nonceHex << "\n";
        cout << "SHA-256: " << digestToHex(digest) << "\n";
    } else {
        cout << "No valid nonce found in range.\n";
    }

    cout << fixed << setprecision(6);
    cout << "Elapsed time: " << elapsed << " seconds\n";
    cout << "Hash rate: " << hashRate << " hashes/second\n";

    return 0;
}
