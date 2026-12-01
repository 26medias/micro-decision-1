/* Standalone Banking77 inference. Generate student_weights.h with export_student.py. */
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#include "student_weights.h"

static uint32_t update(uint32_t crc, unsigned char ch) {
    crc ^= ch;
    for (int i = 0; i < 8; ++i)
        crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0);
    return crc;
}

static char lower(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c + ('a' - 'A');
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) return c;
    return 0;
}

static uint32_t hash_word(uint32_t crc, const char *word, size_t len) {
    for (size_t i = 0; i < len; ++i) crc = update(crc, lower(word[i]));
    return crc;
}

static void count(uint32_t *counts, uint32_t crc) {
    ++counts[(~crc) % BINS];
}

/* Caller supplies a reusable BINS-element buffer. Model constants stay in flash. */
const char *banking_route(const char *text, uint32_t counts[BINS]) {
    for (size_t i = 0; i < BINS; ++i) counts[i] = 0;
    const char *previous = NULL;
    size_t previous_len = 0;
    while (*text) {
        if (!lower(*text)) { ++text; continue; }
        const char *word = text;
        while (lower(*text)) ++text;
        size_t n = (size_t)(text - word);
        count(counts, hash_word(update(~0u, 'w'), word, n));
        if (previous) {
            uint32_t crc = hash_word(update(~0u, 'b'), previous, previous_len);
            count(counts, hash_word(update(crc, ' '), word, n));
        }
        for (size_t j = 0; j < n; ++j) {
            uint32_t crc = update(~0u, 'c');
            crc = update(crc, j ? lower(word[j-1]) : '^');
            crc = update(crc, lower(word[j]));
            count(counts, update(crc, j+1 < n ? lower(word[j+1]) : '$'));
        }
        previous = word;
        previous_len = n;
    }

    float sums[CLASSES] = {0}, norm2 = 0;
    for (size_t i = 0; i < BINS; ++i) {
        if (!counts[i]) continue;
        float x = sqrtf((float)counts[i]) * idf[i];
        norm2 += x*x;
        for (int j = 0; j < CLASSES; ++j) sums[j] += x * weights[i][j];
    }
    /* Multiply all logits by the same norm to avoid a division per class. */
    float norm = norm2 > 0 ? sqrtf(norm2) : 1;
    int best = 0;
    for (int j = 0; j < CLASSES; ++j) {
        sums[j] = sums[j] * scale[j] + norm * bias[j];
        if (sums[j] > sums[best]) best = j;
    }
    return names[best];
}

#ifdef BANKING_CLI
#include <stdio.h>
int main(void) {
    static uint32_t counts[BINS];
    char line[4096];
    while (fgets(line, sizeof line, stdin)) puts(banking_route(line, counts));
    return ferror(stdin) != 0;
}
#endif
