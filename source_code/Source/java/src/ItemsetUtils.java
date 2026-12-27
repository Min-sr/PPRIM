import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Shared server utility class providing file I/O, input validation, correlation counts
 * ({@code Rcount}, {@code Icount}), {@code F_border}, TID-set indexing, and normalization
 * helpers for all PPRIM algorithms.
 */
public final class ItemsetUtils {

    /**
     * Immutable bundle holding validated and deduplicated input data for an MRC algorithm run.
     *
     * @param cleanDb     deep-copied non-empty transactions with duplicate items removed
     * @param uniqueRis   deduplicated list of rare itemsets ({@code RI})
     * @param uniqueSris  deduplicated list of sensitive rare itemsets ({@code SRI})
     * @param uniqueNsris deduplicated list of non-sensitive rare itemsets ({@code NSRI = RI \ SRI})
     */
    public record ValidatedInputs(
            List<List<String>> cleanDb,
            List<List<String>> uniqueRis,
            List<List<String>> uniqueSris,
            List<List<String>> uniqueNsris
    ) {
    }

    /**
     * Immutable pair holding an inverted index table and matching support counts for itemsets.
     *
     * @param indexTable mapping from each itemset key to the set of transaction indices containing it
     * @param supports   mapping from each itemset key to its current integer support count
     */
    public record IndexBundle(
            Map<ItemsetKey, Set<Integer>> indexTable,
            Map<ItemsetKey, Integer> supports
    ) {
    }

    /**
     * Private constructor preventing instantiation of this utility class.
     */
    private ItemsetUtils() {
    }

    /**
     * Counts the number of non-empty lines in a UTF-8 text file.
     *
     * @param filePath path to the input text file
     * @return count of lines that contain at least one non-whitespace character
     * @throws IOException if the file cannot be opened or read
     */
    public static int countLines(Path filePath) throws IOException {
        // Step 1: Stream file line by line using UTF-8 decoding.
        int count = 0;
        try (BufferedReader reader = Files.newBufferedReader(filePath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                // Step 2: Increment counter for non-blank lines.
                if (!line.trim().isEmpty()) {
                    count++;
                }
            }
        }
        return count;
    }

    /**
     * Reads transactions or itemsets from a whitespace-delimited UTF-8 text file.
     * Blank lines are skipped and duplicate items within the same line are removed while preserving order.
     *
     * @param filePath path to the transaction or itemset file
     * @return list of deduplicated transactions/itemsets
     * @throws IOException if the file cannot be opened or read
     */
    public static List<List<String>> readItemsets(Path filePath) throws IOException {
        // Step 1: Prepare result list and open UTF-8 buffered reader.
        List<List<String>> data = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(filePath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                // Step 2: Split on whitespace and deduplicate while maintaining original order.
                String[] tokens = trimmed.split("\\s+");
                Set<String> seen = new LinkedHashSet<>(tokens.length * 2);
                Collections.addAll(seen, tokens);
                data.add(new ArrayList<>(seen));
            }
        }
        return data;
    }

    /**
     * Saves a transaction database to a UTF-8 text file, writing one transaction per line.
     *
     * @param database list of transactions to persist
     * @param filePath output file path
     * @throws IOException if parent directories cannot be created or the file cannot be written
     */
    public static void saveDatabase(List<List<String>> database, Path filePath) throws IOException {
        // Step 1: Ensure parent directory exists if specified.
        if (filePath.getParent() != null) {
            Files.createDirectories(filePath.getParent());
        }
        // Step 2: Write each transaction as space-separated item labels.
        try (BufferedWriter writer = Files.newBufferedWriter(filePath, StandardCharsets.UTF_8)) {
            for (List<String> tx : database) {
                writer.write(String.join(" ", tx));
                writer.newLine();
            }
        }
    }

    /**
     * Creates a deep copy of a transaction database so callers can mutate rows safely.
     *
     * @param database source database
     * @return deep copy with independent inner lists
     */
    public static List<List<String>> deepCopyDatabase(List<List<String>> database) {
        List<List<String>> copy = new ArrayList<>(database.size());
        for (List<String> tx : database) {
            copy.add(new ArrayList<>(tx));
        }
        return copy;
    }

    /**
     * Removes duplicate items inside a single transaction while preserving insertion order.
     *
     * @param tx raw transaction items
     * @return new list containing unique items in first-seen order
     */
    public static List<String> deduplicateItems(List<String> tx) {
        return new ArrayList<>(new LinkedHashSet<>(tx));
    }

    /**
     * Deduplicates a list of itemsets regardless of item order, preserving first-seen itemset order.
     *
     * @param itemsets raw list of itemsets
     * @return list of unique itemsets
     */
    public static List<List<String>> deduplicateItemsets(List<List<String>> itemsets) {
        // Step 1: Track canonical keys already accepted.
        Set<ItemsetKey> seen = new HashSet<>();
        List<List<String>> unique = new ArrayList<>();
        for (List<String> raw : itemsets) {
            // Step 2: Deduplicate items inside the itemset and check canonical uniqueness.
            List<String> dedup = deduplicateItems(raw);
            ItemsetKey key = ItemsetKey.of(dedup);
            if (seen.add(key)) {
                unique.add(dedup);
            }
        }
        return unique;
    }

    /**
     * Validates and normalizes database, rare itemsets, sensitive rare itemsets, and hiding threshold.
     * Checks that the database is non-empty, {@code delta > 0}, no itemset is empty, and (when
     * {@code strict} is {@code true}) verifies {@code SRI ⊆ RI}.
     *
     * @param database               input transaction database {@code D}
     * @param rareItemsets           input rare itemsets {@code RI}
     * @param sensitiveRareItemsets  input sensitive rare itemsets {@code SRI}
     * @param delta                  absolute support threshold ({@code delta = |D| * minFreq})
     * @param strict                 if {@code true}, throws when any SRI is absent from RI
     * @return {@link ValidatedInputs} containing cleaned database and deduplicated RI, SRI, NSRI lists
     * @throws IllegalArgumentException if any validation rule fails
     */
    public static ValidatedInputs validateInputs(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta,
            boolean strict
    ) {
        // Step 1: Check database presence and positive threshold.
        if (database == null || database.isEmpty()) {
            throw new IllegalArgumentException("Input database must not be empty.");
        }
        if (delta <= 0.0 || Double.isNaN(delta)) {
            throw new IllegalArgumentException("Threshold delta must be > 0, received: " + delta);
        }

        // Step 2: Copy non-empty transactions with duplicate items stripped.
        List<List<String>> cleanDb = new ArrayList<>(database.size());
        for (List<String> tx : database) {
            if (tx != null && !tx.isEmpty()) {
                cleanDb.add(deduplicateItems(tx));
            }
        }
        if (cleanDb.isEmpty()) {
            throw new IllegalArgumentException("Database contains no non-empty transactions.");
        }

        // Step 3: Deduplicate RI and SRI and reject empty itemsets.
        List<List<String>> uniqueRis = deduplicateItemsets(rareItemsets);
        List<List<String>> uniqueSris = deduplicateItemsets(sensitiveRareItemsets);
        for (List<String> r : uniqueRis) {
            if (r.isEmpty()) {
                throw new IllegalArgumentException("RI contains an empty itemset.");
            }
        }
        for (List<String> s : uniqueSris) {
            if (s.isEmpty()) {
                throw new IllegalArgumentException("SRI contains an empty itemset.");
            }
        }

        // Step 4: Verify SRI ⊆ RI when strict mode is enabled.
        Set<ItemsetKey> riKeys = new HashSet<>(uniqueRis.size() * 2);
        for (List<String> r : uniqueRis) {
            riKeys.add(ItemsetKey.of(r));
        }
        Set<ItemsetKey> sriKeys = new HashSet<>(uniqueSris.size() * 2);
        for (List<String> s : uniqueSris) {
            ItemsetKey sk = ItemsetKey.of(s);
            if (strict && !riKeys.contains(sk)) {
                throw new IllegalArgumentException("SRI not found in RI (violates SRI ⊆ RI): " + s);
            }
            sriKeys.add(sk);
        }

        // Step 5: Compute NSRI = RI \ SRI preserving order.
        List<List<String>> uniqueNsris = new ArrayList<>();
        for (List<String> r : uniqueRis) {
            if (!sriKeys.contains(ItemsetKey.of(r))) {
                uniqueNsris.add(r);
            }
        }
        return new ValidatedInputs(cleanDb, uniqueRis, uniqueSris, uniqueNsris);
    }

    /**
     * Converts a list of raw itemsets into canonical {@link ItemsetKey} objects.
     *
     * @param itemsets list of itemsets
     * @return list of {@link ItemsetKey} instances preserving order
     */
    public static List<ItemsetKey> toKeys(List<List<String>> itemsets) {
        List<ItemsetKey> keys = new ArrayList<>(itemsets.size());
        for (List<String> it : itemsets) {
            keys.add(ItemsetKey.of(it));
        }
        return keys;
    }

    /**
     * Computes {@code Rcount(T_i) = (1 + RC(T_i)) / |T_i|} for a single transaction (Definition 5).
     * Returns {@code 0.0} for empty transactions to prevent division by zero.
     *
     * @param transaction items currently contained in the transaction
     * @param rareKeys    canonical list of rare itemsets {@code RI}
     * @return computed {@code Rcount} value
     */
    public static double computeRcountSingle(List<String> transaction, List<ItemsetKey> rareKeys) {
        // Step 1: Guard against empty transaction.
        if (transaction == null || transaction.isEmpty()) {
            return 0.0;
        }
        // Step 2: Convert transaction into a HashSet for O(1) membership tests.
        Set<String> txSet = new HashSet<>(transaction.size() * 2);
        txSet.addAll(transaction);
        // Step 3: Count how many rare itemsets are subsets of this transaction.
        int rc = 0;
        for (ItemsetKey rare : rareKeys) {
            if (rare.isSubsetOf(txSet)) {
                rc++;
            }
        }
        // Step 4: Return (1 + RC(T_i)) / |T_i|.
        return (1.0 + rc) / transaction.size();
    }

    /**
     * Precomputes {@code Rcount} for every transaction indexed by integer transaction position.
     * Using integer indices avoids collisions or resets when transaction contents change.
     *
     * @param database transaction database
     * @param rareKeys canonical rare itemsets
     * @return map from transaction index to its {@code Rcount} value
     */
    public static Map<Integer, Double> precomputeRareCounts(List<List<String>> database, List<ItemsetKey> rareKeys) {
        Map<Integer, Double> counts = new HashMap<>(database.size() * 2);
        for (int idx = 0; idx < database.size(); idx++) {
            counts.put(idx, computeRcountSingle(database.get(idx), rareKeys));
        }
        return counts;
    }

    /**
     * Computes {@code Icount} for MRC-MIN: frequency of each item across all rare itemsets {@code RI}.
     *
     * @param rareItemsets list of all rare itemsets {@code RI}
     * @return map from item label to its occurrence count across {@code RI}
     */
    public static Map<String, Integer> calculateIcountMrcMin(List<List<String>> rareItemsets) {
        // Step 1: Initialize counter map.
        Map<String, Integer> icount = new HashMap<>();
        // Step 2: Increment count once per distinct item per rare itemset.
        for (List<String> itemset : rareItemsets) {
            Set<String> unique = new HashSet<>(itemset);
            for (String item : unique) {
                icount.merge(item, 1, Integer::sum);
            }
        }
        return icount;
    }

    /**
     * Computes {@code Icount} for MRC-MAX: frequency of each item across non-sensitive rare itemsets
     * ({@code NSRI = RI \ SRI}).
     *
     * @param rareItemsets          list of all rare itemsets {@code RI}
     * @param sensitiveRareItemsets list of sensitive rare itemsets {@code SRI}
     * @return map from item label to its occurrence count across {@code NSRI}
     */
    public static Map<String, Integer> calculateIcountMrcMax(
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets
    ) {
        // Step 1: Build lookup set of canonical SRI keys.
        Set<ItemsetKey> sriKeys = new HashSet<>(sensitiveRareItemsets.size() * 2);
        for (List<String> sri : sensitiveRareItemsets) {
            sriKeys.add(ItemsetKey.of(sri));
        }
        // Step 2: Count items only inside itemsets belonging to RI \ SRI.
        Map<String, Integer> icount = new HashMap<>();
        for (List<String> itemset : rareItemsets) {
            if (!sriKeys.contains(ItemsetKey.of(itemset))) {
                Set<String> unique = new HashSet<>(itemset);
                for (String item : unique) {
                    icount.merge(item, 1, Integer::sum);
                }
            }
        }
        return icount;
    }

    /**
     * Builds an inverted map from each 1-item to the set of transaction indices containing it.
     *
     * @param database transaction database
     * @return mapping from item label to transaction index set
     */
    public static Map<String, Set<Integer>> buildItemTidSets(List<List<String>> database) {
        Map<String, Set<Integer>> itemTids = new HashMap<>();
        for (int idx = 0; idx < database.size(); idx++) {
            for (String item : database.get(idx)) {
                itemTids.computeIfAbsent(item, k -> new HashSet<>()).add(idx);
            }
        }
        return itemTids;
    }

    /**
     * Builds itemset-to-transaction-index mappings and matching support counts via sorted TID-set intersection.
     *
     * @param itemsets list of itemsets to index
     * @param itemTids precomputed inverted map from 1-items to transaction indices
     * @return {@link IndexBundle} containing both index table and support counts
     */
    public static IndexBundle buildIndexFromTids(List<List<String>> itemsets, Map<String, Set<Integer>> itemTids) {
        // Step 1: Initialize linked maps to keep deterministic key insertion order.
        Map<ItemsetKey, Set<Integer>> indexTable = new LinkedHashMap<>(itemsets.size() * 2);
        Map<ItemsetKey, Integer> supports = new LinkedHashMap<>(itemsets.size() * 2);

        for (List<String> itemset : itemsets) {
            ItemsetKey key = ItemsetKey.of(itemset);
            if (itemset.isEmpty()) {
                indexTable.put(key, new HashSet<>());
                supports.put(key, 0);
                continue;
            }
            // Step 2: Gather TID sets for each item and sort smallest-first for fast intersection.
            List<Set<Integer>> sets = new ArrayList<>(itemset.size());
            for (String it : itemset) {
                sets.add(itemTids.getOrDefault(it, Collections.emptySet()));
            }
            sets.sort(Comparator.comparingInt(Set::size));

            // Step 3: Intersect sequentially with early termination if empty.
            Set<Integer> matched = new HashSet<>(sets.get(0));
            for (int i = 1; i < sets.size() && !matched.isEmpty(); i++) {
                matched.retainAll(sets.get(i));
            }
            indexTable.put(key, matched);
            supports.put(key, matched.size());
        }
        return new IndexBundle(indexTable, supports);
    }

    /**
     * Computes exact supports for each itemset directly from a database.
     *
     * @param itemsets list of target itemsets
     * @param database transaction database
     * @return map from canonical {@link ItemsetKey} to integer support count
     */
    public static Map<ItemsetKey, Integer> computeSupports(List<List<String>> itemsets, List<List<String>> database) {
        Map<String, Set<Integer>> itemTids = buildItemTidSets(database);
        return buildIndexFromTids(itemsets, itemTids).supports();
    }

    /**
     * Counts 1-item supports across the database (used as criterion {@code E(i)} in DM-MRC v2).
     *
     * @param database transaction database
     * @return map from item label to the number of transactions containing it
     */
    public static Map<String, Integer> count1ItemSupport(List<List<String>> database) {
        Map<String, Integer> sup = new HashMap<>();
        for (List<String> tx : database) {
            Set<String> unique = new HashSet<>(tx);
            for (String item : unique) {
                sup.merge(item, 1, Integer::sum);
            }
        }
        return sup;
    }

    /**
     * Computes {@code F_border(i)}: the number of active rare itemsets in {@code [m, n)} with
     * {@code sup >= delta} containing item {@code i}.
     *
     * @param uniqueNsris      canonical list of NSRI items
     * @param nsriSupports     current support map of NSRI keys
     * @param delta            minimum active threshold
     * @param uniqueSris       optional canonical list of SRI keys (used when {@code includeActiveSri} is {@code true})
     * @param sriSupports      optional support map of SRI keys (used when {@code includeActiveSri} is {@code true})
     * @param includeActiveSri if {@code true}, also counts active SRIs in {@code F_border}
     * @return map from item label to its {@code F_border} score
     */
    public static Map<String, Integer> computeFBorder(
            List<List<String>> uniqueNsris,
            Map<ItemsetKey, Integer> nsriSupports,
            double delta,
            List<List<String>> uniqueSris,
            Map<ItemsetKey, Integer> sriSupports,
            boolean includeActiveSri
    ) {
        Map<String, Integer> fBorder = new HashMap<>();
        // Step 1: Count active NSRIs (sup >= delta) per item.
        for (List<String> nsri : uniqueNsris) {
            ItemsetKey nk = ItemsetKey.of(nsri);
            if (nsriSupports.getOrDefault(nk, 0) >= delta) {
                for (String item : nk.getItems()) {
                    fBorder.merge(item, 1, Integer::sum);
                }
            }
        }
        // Step 2: Optionally include active SRIs when mode is rare_active_all.
        if (includeActiveSri && uniqueSris != null && sriSupports != null) {
            for (List<String> sri : uniqueSris) {
                ItemsetKey sk = ItemsetKey.of(sri);
                if (sriSupports.getOrDefault(sk, 0) >= delta) {
                    for (String item : sk.getItems()) {
                        fBorder.merge(item, 1, Integer::sum);
                    }
                }
            }
        }
        return fBorder;
    }

    /**
     * Selects the victim transaction having the smallest {@code Rcount}.
     * Deterministic tie-breaking selects the smallest transaction index.
     *
     * @param candidateIndices set of transaction indices containing the current SRI
     * @param rareCounts       current {@code Rcount} value for each transaction index
     * @return chosen victim transaction index
     * @throws IllegalArgumentException if {@code candidateIndices} is empty
     */
    public static int selectVictimTransaction(Set<Integer> candidateIndices, Map<Integer, Double> rareCounts) {
        if (candidateIndices == null || candidateIndices.isEmpty()) {
            throw new IllegalArgumentException("Candidate transaction set must not be empty.");
        }
        int bestIdx = -1;
        double bestRc = Double.POSITIVE_INFINITY;
        for (int idx : candidateIndices) {
            double rc = rareCounts.getOrDefault(idx, 0.0);
            int cmp = Double.compare(rc, bestRc);
            if (bestIdx == -1 || cmp < 0 || (cmp == 0 && idx < bestIdx)) {
                bestIdx = idx;
                bestRc = rc;
            }
        }
        return bestIdx;
    }

    /**
     * Applies min-max normalization into {@code [0, 1]} for a map of candidate criterion values.
     * If fewer than two candidates exist or all values are equal, every candidate maps to {@code 0.0}.
     *
     * @param values raw criterion value per candidate item
     * @return normalized value map in {@code [0, 1]}
     */
    public static Map<String, Double> normalizeMinMax(Map<String, Double> values) {
        Map<String, Double> result = new HashMap<>(values.size() * 2);
        if (values.size() <= 1) {
            for (String k : values.keySet()) {
                result.put(k, 0.0);
            }
            return result;
        }
        double lo = Double.POSITIVE_INFINITY;
        double hi = Double.NEGATIVE_INFINITY;
        for (double v : values.values()) {
            if (v < lo) {
                lo = v;
            }
            if (v > hi) {
                hi = v;
            }
        }
        double span = hi - lo;
        if (span == 0.0) {
            for (String k : values.keySet()) {
                result.put(k, 0.0);
            }
            return result;
        }
        for (Map.Entry<String, Double> e : values.entrySet()) {
            result.put(e.getKey(), (e.getValue() - lo) / span);
        }
        return result;
    }

    /**
     * Converts a map of rare itemsets back into a deterministically sorted list of item lists.
     *
     * @param rareMap map of canonical rare itemset keys to supports
     * @return sorted list of itemsets
     */
    public static List<List<String>> sortedItemsetList(Collection<ItemsetKey> rareMap) {
        List<ItemsetKey> keys = new ArrayList<>(rareMap);
        Collections.sort(keys);
        List<List<String>> result = new ArrayList<>(keys.size());
        for (ItemsetKey k : keys) {
            result.add(new ArrayList<>(k.getItems()));
        }
        return result;
    }

    /**
     * Verifies internal consistency between an index table, support map, and optional database.
     *
     * @param indexTable mapping from SRI keys to transaction index sets
     * @param supports   mapping from SRI keys to integer supports
     * @param database   optional database for full ground-truth cross-check (may be {@code null})
     * @throws IllegalStateException if any inconsistency is detected
     */
    public static void assertIndexConsistency(
            Map<ItemsetKey, Set<Integer>> indexTable,
            Map<ItemsetKey, Integer> supports,
            List<List<String>> database
    ) {
        List<Set<String>> txSets = null;
        if (database != null) {
            txSets = new ArrayList<>(database.size());
            for (List<String> tx : database) {
                txSets.add(new HashSet<>(tx));
            }
        }
        for (Map.Entry<ItemsetKey, Set<Integer>> entry : indexTable.entrySet()) {
            ItemsetKey key = entry.getKey();
            Set<Integer> idxSet = entry.getValue();
            int sup = supports.getOrDefault(key, -1);
            if (sup != idxSet.size()) {
                throw new IllegalStateException(
                        "Inconsistent support for " + key + ": supports=" + sup + " != indexSize=" + idxSet.size()
                );
            }
            if (txSets != null) {
                Set<Integer> actual = new HashSet<>();
                for (int i = 0; i < txSets.size(); i++) {
                    if (key.isSubsetOf(txSets.get(i))) {
                        actual.add(i);
                    }
                }
                if (!actual.equals(idxSet)) {
                    throw new IllegalStateException(
                            "Index table out of sync with database at " + key + ": " + idxSet + " vs " + actual
                    );
                }
            }
        }
    }

    /**
     * Intersects two sorted ascending integer arrays using a linear two-pointer scan.
     *
     * @param a first sorted ascending array
     * @param b second sorted ascending array
     * @return sorted array containing common elements
     */
    public static int[] intersectSortedArrays(int[] a, int[] b) {
        int maxLen = Math.min(a.length, b.length);
        int[] buf = new int[maxLen];
        int i = 0;
        int j = 0;
        int k = 0;
        while (i < a.length && j < b.length) {
            if (a[i] == b[j]) {
                buf[k++] = a[i];
                i++;
                j++;
            } else if (a[i] < b[j]) {
                i++;
            } else {
                j++;
            }
        }
        return k == buf.length ? buf : Arrays.copyOf(buf, k);
    }

    /**
     * Computes the set difference {@code a \ b} of two sorted ascending integer arrays.
     *
     * @param a source sorted ascending array
     * @param b elements to exclude, sorted ascending
     * @return sorted array containing elements in {@code a} not present in {@code b}
     */
    public static int[] differenceSortedArrays(int[] a, int[] b) {
        int[] buf = new int[a.length];
        int i = 0;
        int j = 0;
        int k = 0;
        while (i < a.length && j < b.length) {
            if (a[i] == b[j]) {
                i++;
                j++;
            } else if (a[i] < b[j]) {
                buf[k++] = a[i++];
            } else {
                j++;
            }
        }
        while (i < a.length) {
            buf[k++] = a[i++];
        }
        return k == buf.length ? buf : Arrays.copyOf(buf, k);
    }
}
