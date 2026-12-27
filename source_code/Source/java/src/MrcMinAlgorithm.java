import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * Server class implementing the <b>MRC-MIN</b> (Minimum Rare Correlation Number - Minimum Counting Item)
 * algorithm from Chen et al., <i>Information Sciences</i> 721 (2025) 122572.
 *
 * <p>Key correctness guarantees:
 * <ul>
 *   <li>Uses integer transaction index keys for {@code Rcount} to prevent collisions when rows change.</li>
 *   <li>Computes {@code Icount} across all rare itemsets {@code RI}.</li>
 *   <li>Enforces strict hiding condition {@code sup(sri, D') < delta} via {@code while (sup >= delta)}.</li>
 *   <li>Supports optional Lazy Min-Heap acceleration while keeping output identical to linear scan.</li>
 * </ul>
 */
public class MrcMinAlgorithm {

    /**
     * Entry stored in the per-SRI lazy min-heap ordered by {@code (rcount, txIndex)}.
     *
     * @param rcount  snapshot of transaction {@code Rcount} when inserted
     * @param txIndex transaction index in the database
     */
    private record HeapEntry(double rcount, int txIndex) implements Comparable<HeapEntry> {
        /**
         * Compares heap entries by {@code rcount} ascending, breaking ties by {@code txIndex} ascending.
         *
         * @param other another heap entry
         * @return negative, zero, or positive integer
         */
        @Override
        public int compareTo(HeapEntry other) {
            int cmp = Double.compare(this.rcount, other.rcount);
            return cmp != 0 ? cmp : Integer.compare(this.txIndex, other.txIndex);
        }
    }

    /** Flag controlling whether {@code SRI ⊆ RI} strict input validation is enforced. */
    private final boolean strictValidation;

    /** Flag enabling Lazy Min-Heap victim transaction selection. */
    private final boolean useLazyHeap;

    /** Counter recording how many victim selections encountered a tied minimum {@code Rcount}. */
    private int lastTieSteps;

    /** Counter recording the total number of victim deletion steps in the most recent run. */
    private int lastDeletionSteps;

    /**
     * Constructs an {@code MrcMinAlgorithm} server instance with default settings
     * (strict validation enabled, Lazy Min-Heap disabled).
     */
    public MrcMinAlgorithm() {
        this(true, false);
    }

    /**
     * Constructs an {@code MrcMinAlgorithm} server instance with configurable validation and heap usage.
     *
     * @param strictValidation if {@code true}, validates that every SRI belongs to RI
     * @param useLazyHeap      if {@code true}, uses Lazy Min-Heap for victim selection
     */
    public MrcMinAlgorithm(boolean strictValidation, boolean useLazyHeap) {
        this.strictValidation = strictValidation;
        this.useLazyHeap = useLazyHeap;
        this.lastTieSteps = 0;
        this.lastDeletionSteps = 0;
    }

    /**
     * Sanitizes a transaction database to hide all sensitive rare itemsets under threshold {@code delta}.
     *
     * @param database              original transaction database {@code D}
     * @param rareItemsets          rare itemsets {@code RI}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 absolute support threshold ({@code |D| * minFreq})
     * @return sanitized database {@code D'} where every SRI has support strictly less than {@code delta}
     */
    public List<List<String>> sanitize(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta
    ) {
        // Step 1: Validate inputs and deduplicate database, RI, and SRI.
        ItemsetUtils.ValidatedInputs validated = ItemsetUtils.validateInputs(
                database, rareItemsets, sensitiveRareItemsets, delta, strictValidation
        );
        List<List<String>> sanDb = validated.cleanDb();
        List<List<String>> uniqueRis = validated.uniqueRis();
        List<List<String>> uniqueSris = validated.uniqueSris();
        List<ItemsetKey> rareKeys = ItemsetUtils.toKeys(uniqueRis);
        this.lastTieSteps = 0;
        this.lastDeletionSteps = 0;

        // Step 2: Precompute Icount on ALL rare itemsets (MRC-MIN rule) and Rcount per transaction index.
        Map<String, Integer> icount = ItemsetUtils.calculateIcountMrcMin(uniqueRis);
        Map<Integer, Double> rareCounts = ItemsetUtils.precomputeRareCounts(sanDb, rareKeys);

        // Step 3: Build inverted index table and initial supports for all SRIs.
        Map<String, Set<Integer>> itemTids = ItemsetUtils.buildItemTidSets(sanDb);
        ItemsetUtils.IndexBundle idxBundle = ItemsetUtils.buildIndexFromTids(uniqueSris, itemTids);
        Map<ItemsetKey, Set<Integer>> indexTable = idxBundle.indexTable();
        Map<ItemsetKey, Integer> supports = idxBundle.supports();
        ItemsetUtils.assertIndexConsistency(indexTable, supports, null);

        // Step 4: Build reverse lookup item -> SRI keys containing that item for fast updates.
        Map<String, List<ItemsetKey>> itemToSris = new HashMap<>();
        for (ItemsetKey sk : indexTable.keySet()) {
            for (String item : sk.getItems()) {
                itemToSris.computeIfAbsent(item, k -> new java.util.ArrayList<>()).add(sk);
            }
        }

        // Step 5: Optionally initialize per-SRI lazy min-heaps.
        Map<ItemsetKey, PriorityQueue<HeapEntry>> sriHeaps = null;
        if (useLazyHeap) {
            sriHeaps = new HashMap<>(indexTable.size() * 2);
            for (Map.Entry<ItemsetKey, Set<Integer>> e : indexTable.entrySet()) {
                PriorityQueue<HeapEntry> pq = new PriorityQueue<>(Math.max(1, e.getValue().size()));
                for (int txIdx : e.getValue()) {
                    pq.add(new HeapEntry(rareCounts.get(txIdx), txIdx));
                }
                sriHeaps.put(e.getKey(), pq);
            }
        }

        // Step 6: Iteratively hide each sensitive rare itemset until sup(sri) < delta.
        for (List<String> sri : uniqueSris) {
            ItemsetKey sriKey = ItemsetKey.of(sri);
            while (supports.getOrDefault(sriKey, 0) >= delta) {
                Set<Integer> candidates = indexTable.get(sriKey);
                if (candidates == null || candidates.isEmpty()) {
                    break;
                }

                // Step 6a: Select victim transaction with minimum Rcount (tie-break: lowest index).
                int victimIdx;
                if (useLazyHeap) {
                    victimIdx = popValidVictim(sriHeaps.get(sriKey), candidates, rareCounts);
                } else {
                    victimIdx = selectVictimAndTrackTie(candidates, rareCounts);
                }
                List<String> victimTx = sanDb.get(victimIdx);

                // Step 6b: Select victim item with minimum Icount (tie-break: lexicographical item).
                String victimItem = selectMinIcountItem(sri, icount);

                // Step 6c: Guard against stale index membership.
                if (!victimTx.contains(victimItem)) {
                    candidates.remove(victimIdx);
                    supports.put(sriKey, candidates.size());
                    continue;
                }

                // Step 6d: Delete victim item from victim transaction.
                victimTx.remove(victimItem);
                this.lastDeletionSteps++;

                // Step 6e: Recompute Rcount for the modified transaction (both RC and |T| updated).
                double newRc = ItemsetUtils.computeRcountSingle(victimTx, rareKeys);
                rareCounts.put(victimIdx, newRc);

                // Step 6f: Update index table and supports for every SRI containing victimItem.
                List<ItemsetKey> affectedSris = itemToSris.getOrDefault(victimItem, List.of());
                for (ItemsetKey otherKey : affectedSris) {
                    Set<Integer> idxSet = indexTable.get(otherKey);
                    if (idxSet.remove(victimIdx)) {
                        supports.put(otherKey, supports.get(otherKey) - 1);
                    }
                }

                // Step 6g: Push updated Rcount lazily into heaps of SRIs that still contain victimIdx.
                if (useLazyHeap) {
                    for (Map.Entry<ItemsetKey, Set<Integer>> e : indexTable.entrySet()) {
                        if (e.getValue().contains(victimIdx)) {
                            sriHeaps.get(e.getKey()).add(new HeapEntry(newRc, victimIdx));
                        }
                    }
                }
            }
        }

        // Step 7: Verify post-sanitization index consistency and return sanitized database.
        ItemsetUtils.assertIndexConsistency(indexTable, supports, sanDb);
        return sanDb;
    }

    /**
     * Pops the minimum valid transaction index from a lazy min-heap, skipping stale snapshots.
     *
     * @param heap       priority queue of {@link HeapEntry} snapshots
     * @param candidates active transaction indices currently containing the SRI
     * @param rareCounts current authoritative {@code Rcount} map
     * @return chosen victim transaction index
     */
    private int popValidVictim(
            PriorityQueue<HeapEntry> heap,
            Set<Integer> candidates,
            Map<Integer, Double> rareCounts
    ) {
        while (heap != null && !heap.isEmpty()) {
            HeapEntry entry = heap.poll();
            if (candidates.contains(entry.txIndex())
                    && Double.compare(entry.rcount(), rareCounts.getOrDefault(entry.txIndex(), 0.0)) == 0) {
                return entry.txIndex();
            }
        }
        return ItemsetUtils.selectVictimTransaction(candidates, rareCounts);
    }

    /**
     * Selects the victim transaction via linear scan and tracks whether minimum {@code Rcount} was tied.
     *
     * @param candidates set of candidate transaction indices
     * @param rareCounts current {@code Rcount} map
     * @return chosen victim transaction index
     */
    private int selectVictimAndTrackTie(Set<Integer> candidates, Map<Integer, Double> rareCounts) {
        int bestIdx = -1;
        double bestRc = Double.POSITIVE_INFINITY;
        int minCount = 0;
        for (int idx : candidates) {
            double rc = rareCounts.getOrDefault(idx, 0.0);
            int cmp = Double.compare(rc, bestRc);
            if (bestIdx == -1 || cmp < 0) {
                bestRc = rc;
                bestIdx = idx;
                minCount = 1;
            } else if (cmp == 0) {
                minCount++;
                if (idx < bestIdx) {
                    bestIdx = idx;
                }
            }
        }
        if (minCount > 1) {
            this.lastTieSteps++;
        }
        return bestIdx;
    }

    /**
     * Chooses the item inside {@code sri} with the smallest {@code Icount}, breaking ties lexicographically.
     *
     * @param sri    candidate items in the sensitive rare itemset
     * @param icount precomputed item correlation counts
     * @return selected victim item label
     */
    private String selectMinIcountItem(List<String> sri, Map<String, Integer> icount) {
        String bestItem = sri.get(0);
        int bestCount = icount.getOrDefault(bestItem, 0);
        for (int i = 1; i < sri.size(); i++) {
            String item = sri.get(i);
            int cnt = icount.getOrDefault(item, 0);
            if (cnt < bestCount || (cnt == bestCount && item.compareTo(bestItem) < 0)) {
                bestItem = item;
                bestCount = cnt;
            }
        }
        return bestItem;
    }

    /**
     * Returns whether Lazy Min-Heap acceleration is enabled on this server instance.
     *
     * @return {@code true} if Lazy Min-Heap is active
     */
    public boolean isUseLazyHeap() {
        return useLazyHeap;
    }

    /**
     * Returns the number of tied minimum {@code Rcount} steps recorded during the last linear-scan run.
     *
     * @return tie step count
     */
    public int getLastTieSteps() {
        return lastTieSteps;
    }

    /**
     * Returns the total number of item deletions executed in the last {@link #sanitize} invocation.
     *
     * @return deletion step count
     */
    public int getLastDeletionSteps() {
        return lastDeletionSteps;
    }
}
