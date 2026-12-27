import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Server class performing exact rare itemset mining in the relative frequency interval
 * {@code [minFreq, maxFreq)} using Eclat depth-first search over sorted {@code int[]} TID lists.
 *
 * <p>Using sorted primitive arrays instead of dense {@code BitSet} objects keeps memory usage low
 * on large sparse datasets such as Retail and Chainstore while executing intersections in linear time.</p>
 */
public final class RareItemsetMiner {

    /**
     * Internal representation of a single item or candidate paired with its sorted TID list.
     *
     * @param item item label
     * @param tids sorted ascending array of transaction indices containing {@code item}
     */
    private record ItemTids(String item, int[] tids) {
    }

    /**
     * Private constructor preventing instantiation; all mining operations are static server methods.
     */
    private RareItemsetMiner() {
    }

    /**
     * Mines all exact rare itemsets satisfying {@code minFreq <= sup(X) / |D| < maxFreq}.
     *
     * @param database input transaction database
     * @param minFreq  lower relative frequency bound (inclusive)
     * @param maxFreq  upper relative frequency bound (exclusive)
     * @return map from each canonical rare {@link ItemsetKey} to its integer support count
     * @throws IllegalArgumentException if {@code minFreq} or {@code maxFreq} is outside valid bounds
     */
    public static Map<ItemsetKey, Integer> mineRareItemsets(
            List<List<String>> database,
            double minFreq,
            double maxFreq
    ) {
        // Step 1: Validate database and frequency thresholds.
        int nTx = database.size();
        if (nTx == 0) {
            return Collections.emptyMap();
        }
        if (!(0.0 <= minFreq && minFreq < maxFreq && maxFreq <= 1.0)) {
            throw new IllegalArgumentException(
                    "Invalid frequency interval (minFreq, maxFreq): (" + minFreq + ", " + maxFreq + ")"
            );
        }

        // Step 2: Compute exact integer minimum support and exclusive maximum support.
        int minSup = (int) Math.ceil(minFreq * nTx - 1e-12);
        double maxSupExclusive = maxFreq * nTx;

        // Step 3: Build sorted ascending TID arrays for every 1-item (transactions scanned in ascending TID order).
        Map<String, List<Integer>> rawTids = buildSortedTidLists(database);
        Map<String, int[]> itemTids = new HashMap<>(rawTids.size() * 2);
        for (Map.Entry<String, List<Integer>> e : rawTids.entrySet()) {
            List<Integer> list = e.getValue();
            if (list.size() >= minSup) {
                int[] arr = new int[list.size()];
                for (int i = 0; i < list.size(); i++) {
                    arr[i] = list.get(i);
                }
                itemTids.put(e.getKey(), arr);
            }
        }

        // Step 4: Run Eclat DFS from sorted 1-item candidates.
        return runEclatFromArrays(itemTids, minSup, maxSupExclusive);
    }

    /**
     * Builds sorted 1-item TID arrays once for repeated fast post-sanitization re-mining (e.g. grid search).
     *
     * @param database original transaction database
     * @return map from each 1-item to its sorted ascending array of transaction indices
     */
    public static Map<String, int[]> buildOriginalTidArrays(List<List<String>> database) {
        Map<String, List<Integer>> rawTids = buildSortedTidLists(database);
        Map<String, int[]> arrays = new HashMap<>(rawTids.size() * 2);
        for (Map.Entry<String, List<Integer>> e : rawTids.entrySet()) {
            List<Integer> list = e.getValue();
            int[] arr = new int[list.size()];
            for (int i = 0; i < list.size(); i++) {
                arr[i] = list.get(i);
            }
            arrays.put(e.getKey(), arr);
        }
        return arrays;
    }

    /**
     * Mines exact rare itemsets of a sanitized database by subtracting only modified transactions
     * from the prebuilt original TID arrays.
     *
     * @param origDb   original database aligned by index with {@code sanDb}
     * @param origTids prebuilt original 1-item TID arrays from {@link #buildOriginalTidArrays(List)}
     * @param sanDb    sanitized database produced by deleting items from {@code origDb}
     * @param minFreq  lower relative frequency bound (inclusive)
     * @param maxFreq  upper relative frequency bound (exclusive)
     * @return map from each canonical rare {@link ItemsetKey} in {@code sanDb} to its support
     */
    public static Map<ItemsetKey, Integer> mineRareItemsetsFromUpdatedTids(
            List<List<String>> origDb,
            Map<String, int[]> origTids,
            List<List<String>> sanDb,
            double minFreq,
            double maxFreq
    ) {
        // Step 1: Compute support boundaries.
        int nTx = origDb.size();
        if (nTx == 0) {
            return Collections.emptyMap();
        }
        int minSup = (int) Math.ceil(minFreq * nTx - 1e-12);
        double maxSupExclusive = maxFreq * nTx;

        // Step 2: Detect deleted items per transaction index.
        Map<String, List<Integer>> removedByItem = new HashMap<>();
        for (int idx = 0; idx < nTx; idx++) {
            List<String> origTx = origDb.get(idx);
            List<String> sanTx = sanDb.get(idx);
            if (origTx != sanTx && origTx.size() != sanTx.size()) {
                Set<String> sanSet = new HashSet<>(sanTx);
                for (String it : origTx) {
                    if (!sanSet.contains(it)) {
                        removedByItem.computeIfAbsent(it, k -> new ArrayList<>()).add(idx);
                    }
                }
            }
        }

        // Step 3: Build updated TID arrays only for items that lost transactions.
        Map<String, int[]> updatedTids = new HashMap<>(origTids.size() * 2);
        for (Map.Entry<String, int[]> e : origTids.entrySet()) {
            String item = e.getKey();
            int[] base = e.getValue();
            List<Integer> removedList = removedByItem.get(item);
            int[] effective;
            if (removedList == null) {
                effective = base;
            } else {
                int[] removed = new int[removedList.size()];
                for (int i = 0; i < removedList.size(); i++) {
                    removed[i] = removedList.get(i);
                }
                effective = ItemsetUtils.differenceSortedArrays(base, removed);
            }
            if (effective.length >= minSup) {
                updatedTids.put(item, effective);
            }
        }

        // Step 4: Execute Eclat DFS (use packed long[] bitsets for compact dense domains like RecordLink).
        if (updatedTids.size() <= 512 && nTx <= 1_000_000) {
            return runEclatFromBitsets(updatedTids, nTx, minSup, maxSupExclusive);
        }
        return runEclatFromArrays(updatedTids, minSup, maxSupExclusive);
    }

    /**
     * Internal representation of a candidate itemset extension paired with a packed {@code long[]} bitset.
     *
     * @param item  item label
     * @param bits  packed bitset indexed by transaction ID
     * @param count exact number of set bits (support)
     */
    private record ItemBitset(String item, long[] bits, int count) {
    }

    /**
     * Converts sorted TID arrays into packed {@code long[]} bitsets and executes Eclat DFS.
     * Ideal for dense datasets with moderate item alphabets where bitwise AND + {@code Long.bitCount}
     * outperforms linear array merges by an order of magnitude.
     *
     * @param itemTids        map of frequent 1-items to sorted TID arrays
     * @param nTx             total transaction count determining bitset word length
     * @param minSup          minimum absolute support (inclusive)
     * @param maxSupExclusive maximum absolute support (exclusive)
     * @return map of discovered rare itemsets to exact support counts
     */
    private static Map<ItemsetKey, Integer> runEclatFromBitsets(
            Map<String, int[]> itemTids,
            int nTx,
            int minSup,
            double maxSupExclusive
    ) {
        // Step 1: Pack each 1-item's sorted TID array into a long[] bitset.
        int nWords = (nTx + 63) >>> 6;
        List<ItemBitset> candidates = new ArrayList<>(itemTids.size());
        for (Map.Entry<String, int[]> e : itemTids.entrySet()) {
            int[] tids = e.getValue();
            long[] bits = new long[nWords];
            for (int tid : tids) {
                bits[tid >>> 6] |= (1L << (tid & 63));
            }
            candidates.add(new ItemBitset(e.getKey(), bits, tids.length));
        }

        // Step 2: Sort 1-items by ascending support then lexicographical item label.
        candidates.sort(Comparator.comparingInt(ItemBitset::count)
                .thenComparing(ItemBitset::item));

        // Step 3: Execute recursive bitwise Eclat DFS with reusable scratch buffer per level.
        Map<ItemsetKey, Integer> rare = new HashMap<>();
        ItemsetKey emptyPrefix = ItemsetKey.of(Collections.emptyList());
        eclatBitsetDfs(emptyPrefix, candidates, nWords, minSup, maxSupExclusive, rare);
        return rare;
    }

    /**
     * Recursive Eclat depth-first search intersecting sibling packed {@code long[]} bitsets.
     *
     * @param prefix          current itemset prefix
     * @param candidates      candidate extensions with support {@code >= minSup}
     * @param nWords          number of 64-bit words per bitset
     * @param minSup          minimum absolute support (inclusive)
     * @param maxSupExclusive maximum absolute support (exclusive)
     * @param rareOut         output map collecting rare itemsets and their supports
     */
    private static void eclatBitsetDfs(
            ItemsetKey prefix,
            List<ItemBitset> candidates,
            int nWords,
            int minSup,
            double maxSupExclusive,
            Map<ItemsetKey, Integer> rareOut
    ) {
        long[] scratch = new long[nWords];
        for (int i = 0; i < candidates.size(); i++) {
            // Step 1: Extend prefix with current candidate and record if inside rare interval.
            ItemBitset current = candidates.get(i);
            ItemsetKey nextPrefix = prefix.withItem(current.item());
            if (current.count() < maxSupExclusive) {
                rareOut.put(nextPrefix, current.count());
            }

            // Step 2: Intersect current bitset with each subsequent sibling via bitwise AND + popcount.
            long[] curBits = current.bits();
            List<ItemBitset> nextCandidates = new ArrayList<>();
            for (int j = i + 1; j < candidates.size(); j++) {
                ItemBitset sibling = candidates.get(j);
                long[] sibBits = sibling.bits();
                int count = 0;
                for (int w = 0; w < nWords; w++) {
                    long inter = curBits[w] & sibBits[w];
                    scratch[w] = inter;
                    count += Long.bitCount(inter);
                }
                if (count >= minSup) {
                    nextCandidates.add(new ItemBitset(sibling.item(), scratch.clone(), count));
                }
            }

            // Step 3: Recurse if valid extensions exist.
            if (!nextCandidates.isEmpty()) {
                eclatBitsetDfs(nextPrefix, nextCandidates, nWords, minSup, maxSupExclusive, rareOut);
            }
        }
    }

    /**
     * Collects deduplicated sorted transaction indices for every 1-item in the database.
     *
     * @param database transaction database
     * @return map from item label to ascending list of unique transaction indices
     */
    private static Map<String, List<Integer>> buildSortedTidLists(List<List<String>> database) {
        Map<String, List<Integer>> raw = new HashMap<>();
        for (int tid = 0; tid < database.size(); tid++) {
            Set<String> unique = new HashSet<>(database.get(tid));
            for (String item : unique) {
                raw.computeIfAbsent(item, k -> new ArrayList<>()).add(tid);
            }
        }
        return raw;
    }

    /**
     * Initializes sorted 1-item candidate list and invokes recursive Eclat DFS.
     *
     * @param itemTids        map of frequent 1-items ({@code len >= minSup}) to sorted TID arrays
     * @param minSup          minimum absolute support (inclusive)
     * @param maxSupExclusive maximum absolute support (exclusive)
     * @return map of discovered rare itemsets to support counts
     */
    private static Map<ItemsetKey, Integer> runEclatFromArrays(
            Map<String, int[]> itemTids,
            int minSup,
            double maxSupExclusive
    ) {
        // Step 1: Sort 1-items by ascending support then lexicographical item label.
        List<ItemTids> candidates = new ArrayList<>(itemTids.size());
        for (Map.Entry<String, int[]> e : itemTids.entrySet()) {
            candidates.add(new ItemTids(e.getKey(), e.getValue()));
        }
        candidates.sort(Comparator.comparingInt((ItemTids it) -> it.tids().length)
                .thenComparing(ItemTids::item));

        // Step 2: Launch recursive depth-first exploration.
        Map<ItemsetKey, Integer> rare = new HashMap<>();
        ItemsetKey emptyPrefix = ItemsetKey.of(Collections.emptyList());
        eclatDfs(emptyPrefix, candidates, minSup, maxSupExclusive, rare);
        return rare;
    }

    /**
     * Recursive Eclat depth-first search intersecting sibling TID arrays.
     *
     * @param prefix          current itemset prefix
     * @param candidates      candidate extensions with support {@code >= minSup}
     * @param minSup          minimum absolute support (inclusive)
     * @param maxSupExclusive maximum absolute support (exclusive)
     * @param rareOut         output map collecting rare itemsets and their supports
     */
    private static void eclatDfs(
            ItemsetKey prefix,
            List<ItemTids> candidates,
            int minSup,
            double maxSupExclusive,
            Map<ItemsetKey, Integer> rareOut
    ) {
        for (int i = 0; i < candidates.size(); i++) {
            // Step 1: Extend prefix with current candidate and record if inside rare interval.
            ItemTids current = candidates.get(i);
            ItemsetKey nextPrefix = prefix.withItem(current.item());
            int sup = current.tids().length;
            if (sup < maxSupExclusive) {
                rareOut.put(nextPrefix, sup);
            }

            // Step 2: Intersect current candidate's TID list with all subsequent siblings.
            List<ItemTids> nextCandidates = new ArrayList<>();
            for (int j = i + 1; j < candidates.size(); j++) {
                ItemTids sibling = candidates.get(j);
                int[] inter = ItemsetUtils.intersectSortedArrays(current.tids(), sibling.tids());
                if (inter.length >= minSup) {
                    nextCandidates.add(new ItemTids(sibling.item(), inter));
                }
            }

            // Step 3: Recurse if any valid extensions remain.
            if (!nextCandidates.isEmpty()) {
                eclatDfs(nextPrefix, nextCandidates, minSup, maxSupExclusive, rareOut);
            }
        }
    }
}
