import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Server class implementing <b>Incremental MRC v2</b>, maintaining persistent state across
 * transaction insertions, soft deletions (tombstones), and hiding threshold updates.
 *
 * <p>Supports three rare-itemset maintenance strategies:
 * <ul>
 *   <li>{@code static}: keeps initial {@code RI} without re-mining.</li>
 *   <li>{@code remine}: always re-mines {@code RI(D_new)} with Eclat on update.</li>
 *   <li>{@code hybrid}: re-mines {@code RI(D_new)} only when {@code changeRatio > reminingThreshold}.</li>
 * </ul>
 */
public class IncrementalMrcAlgorithm {

    /** Strategy constant keeping existing rare itemsets unchanged. */
    public static final String STRATEGY_STATIC = "static";

    /** Strategy constant forcing rare itemset re-mining on every delta update. */
    public static final String STRATEGY_REMINE = "remine";

    /** Strategy constant re-mining only when change ratio exceeds the threshold. */
    public static final String STRATEGY_HYBRID = "hybrid";

    /**
     * Persistent state preserved between incremental update calls.
     */
    public static class State {
        /** Original database aligned by index (soft-deleted rows become empty lists). */
        public List<List<String>> origDb;

        /** Sanitized database aligned by index (soft-deleted rows become empty lists). */
        public List<List<String>> sanitizedDb;

        /** Current rare itemset list {@code RI}. */
        public List<List<String>> ris;

        /** Canonical rare itemset keys matching {@link #ris}. */
        public List<ItemsetKey> rareKeys;

        /** Current sensitive rare itemset list {@code SRI}. */
        public List<List<String>> sris;

        /** Current non-sensitive rare itemset list {@code NSRI}. */
        public List<List<String>> nsris;

        /** Inverted index mapping each SRI key to active transaction indices containing it. */
        public Map<ItemsetKey, Set<Integer>> tidSet;

        /** Current support count of each SRI key. */
        public Map<ItemsetKey, Integer> supports;

        /** Current {@code Rcount} value per transaction index. */
        public Map<Integer, Double> rareCounts;

        /** Current item correlation count {@code Icount}. */
        public Map<String, Integer> icount;

        /** Active hiding threshold {@code delta}. */
        public double delta;

        /** MRC selection mode ({@code "min"} or {@code "max"}). */
        public String mode;

        /** Optional lower relative frequency bound used for re-mining. */
        public Double minFreq;

        /** Optional upper relative frequency bound used for re-mining. */
        public Double maxFreq;

        /** Reverse lookup mapping each item to SRI keys containing it. */
        public Map<String, List<ItemsetKey>> itemToSris;

        /** Count of non-deleted (active) transactions currently tracked. */
        public int activeCount;

        /**
         * Constructs an incremental MRC state snapshot.
         *
         * @param origDb      copy of original database
         * @param sanitizedDb working sanitized database
         * @param ris         rare itemsets
         * @param sris        sensitive rare itemsets
         * @param nsris       non-sensitive rare itemsets
         * @param tidSet      SRI inverted index
         * @param supports    SRI supports
         * @param rareCounts  per-transaction {@code Rcount}
         * @param icount      per-item {@code Icount}
         * @param delta       active threshold
         * @param mode        {@code "min"} or {@code "max"}
         * @param minFreq     optional lower rare frequency bound
         * @param maxFreq     optional upper rare frequency bound
         */
        public State(
                List<List<String>> origDb,
                List<List<String>> sanitizedDb,
                List<List<String>> ris,
                List<List<String>> sris,
                List<List<String>> nsris,
                Map<ItemsetKey, Set<Integer>> tidSet,
                Map<ItemsetKey, Integer> supports,
                Map<Integer, Double> rareCounts,
                Map<String, Integer> icount,
                double delta,
                String mode,
                Double minFreq,
                Double maxFreq
        ) {
            this.origDb = origDb;
            this.sanitizedDb = sanitizedDb;
            this.ris = ris;
            this.rareKeys = ItemsetUtils.toKeys(ris);
            this.sris = sris;
            this.nsris = nsris;
            this.tidSet = tidSet;
            this.supports = supports;
            this.rareCounts = rareCounts;
            this.icount = icount;
            this.delta = delta;
            this.mode = mode;
            this.minFreq = minFreq;
            this.maxFreq = maxFreq;
            this.itemToSris = new HashMap<>();
            for (List<String> sri : sris) {
                ItemsetKey sk = ItemsetKey.of(sri);
                for (String item : sk.getItems()) {
                    this.itemToSris.computeIfAbsent(item, k -> new ArrayList<>()).add(sk);
                }
            }
            int active = 0;
            for (List<String> tx : origDb) {
                if (!tx.isEmpty()) {
                    active++;
                }
            }
            this.activeCount = active;
        }

        /**
         * Returns the active (non-deleted) rows of the original database.
         *
         * @return list of active original transactions
         */
        public List<List<String>> getActiveOrigDb() {
            List<List<String>> active = new ArrayList<>(activeCount);
            for (List<String> tx : origDb) {
                if (!tx.isEmpty()) {
                    active.add(tx);
                }
            }
            return active;
        }

        /**
         * Returns the active (non-deleted) rows of the sanitized database.
         *
         * @return list of active sanitized transactions
         */
        public List<List<String>> getActiveSanitizedDb() {
            List<List<String>> active = new ArrayList<>(activeCount);
            for (int i = 0; i < sanitizedDb.size(); i++) {
                if (!origDb.get(i).isEmpty()) {
                    active.add(sanitizedDb.get(i));
                }
            }
            return active;
        }
    }

    /**
     * Statistics returned after applying one incremental delta batch.
     *
     * @param inserted     number of inserted non-empty transactions
     * @param deleted      number of deleted transaction indices processed
     * @param changeRatio  fraction {@code (deleted + inserted) / oldActive}
     * @param remined      whether rare itemsets were re-mined during this update
     * @param oldRiCount   RI cardinality before the update
     * @param newRiCount   RI cardinality after the update
     * @param affectedSris number of SRIs whose support exceeded or met {@code delta}
     * @param edits        number of item deletions performed during this update
     */
    public record UpdateStats(
            int inserted,
            int deleted,
            double changeRatio,
            boolean remined,
            int oldRiCount,
            int newRiCount,
            int affectedSris,
            int edits
    ) {
    }

    /**
     * Result pair returned by {@link #applyDelta}.
     *
     * @param state       updated persistent state
     * @param sanitizedDb active sanitized database view
     * @param stats       update execution statistics
     */
    public record UpdateResult(State state, List<List<String>> sanitizedDb, UpdateStats stats) {
    }

    /** Default mode ({@code "min"} or {@code "max"}). */
    private final String mode;

    /** Whether strict {@code SRI ⊆ RI} input validation is enforced during initialization. */
    private final boolean strictValidation;

    /**
     * Constructs an {@code IncrementalMrcAlgorithm} server instance using MRC-MIN mode.
     */
    public IncrementalMrcAlgorithm() {
        this("min", true);
    }

    /**
     * Constructs an {@code IncrementalMrcAlgorithm} server instance with explicit mode and validation.
     *
     * @param mode             {@code "min"} for MRC-MIN or {@code "max"} for MRC-MAX
     * @param strictValidation if {@code true}, validates {@code SRI ⊆ RI}
     */
    public IncrementalMrcAlgorithm(String mode, boolean strictValidation) {
        if (!"min".equals(mode) && !"max".equals(mode)) {
            throw new IllegalArgumentException("Invalid Incremental MRC mode: " + mode);
        }
        this.mode = mode;
        this.strictValidation = strictValidation;
    }

    /**
     * Initializes persistent state on the base database and performs initial hiding of active SRIs.
     *
     * @param database              initial base database {@code D_base}
     * @param rareItemsets          rare itemsets mined from {@code D_base}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 initial hiding threshold
     * @param minFreq               optional lower rare frequency bound for hybrid/remine updates
     * @param maxFreq               optional upper rare frequency bound for hybrid/remine updates
     * @return initialized {@link State} after sanitizing {@code D_base}
     */
    public State initState(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta,
            Double minFreq,
            Double maxFreq
    ) {
        // Step 1: Validate inputs and clone original database.
        ItemsetUtils.ValidatedInputs validated = ItemsetUtils.validateInputs(
                database, rareItemsets, sensitiveRareItemsets, delta, strictValidation
        );
        List<List<String>> sanDb = validated.cleanDb();
        List<List<String>> origDb = ItemsetUtils.deepCopyDatabase(sanDb);
        List<List<String>> uniqueRis = validated.uniqueRis();
        List<List<String>> uniqueSris = validated.uniqueSris();
        List<List<String>> uniqueNsris = validated.uniqueNsris();

        // Step 2: Compute initial Icount, Rcount, and SRI inverted index.
        Map<String, Integer> icount = "min".equals(mode)
                ? ItemsetUtils.calculateIcountMrcMin(uniqueRis)
                : ItemsetUtils.calculateIcountMrcMax(uniqueRis, uniqueSris);
        Map<Integer, Double> rareCounts = ItemsetUtils.precomputeRareCounts(sanDb, ItemsetUtils.toKeys(uniqueRis));
        Map<String, Set<Integer>> itemTids = ItemsetUtils.buildItemTidSets(sanDb);
        ItemsetUtils.IndexBundle bundle = ItemsetUtils.buildIndexFromTids(uniqueSris, itemTids);

        // Step 3: Build state object and hide all currently exposed SRIs.
        State state = new State(
                origDb, sanDb, uniqueRis, uniqueSris, uniqueNsris,
                bundle.indexTable(), bundle.supports(), rareCounts, icount,
                delta, mode, minFreq, maxFreq
        );
        List<List<String>> affected = collectAffectedSris(state);
        runMrcOnSris(state, affected);
        return state;
    }

    /**
     * Applies inserted transactions, soft deletions, and/or a new hiding threshold to existing state.
     *
     * @param state             persistent state to update in place
     * @param insertedTxs       batch of newly appended transactions ({@code ΔD})
     * @param deletedIndices    transaction indices to soft-delete (tombstone)
     * @param deltaNew          optional new threshold {@code delta_new}; {@code null} keeps current
     * @param riStrategy        one of {@code static}, {@code remine}, or {@code hybrid}
     * @param reminingThreshold change-ratio cutoff triggering re-mining in {@code hybrid} mode
     * @return {@link UpdateResult} containing updated state, active sanitized database, and statistics
     */
    public UpdateResult applyDelta(
            State state,
            List<List<String>> insertedTxs,
            List<Integer> deletedIndices,
            Double deltaNew,
            String riStrategy,
            double reminingThreshold
    ) {
        if (!STRATEGY_STATIC.equals(riStrategy) && !STRATEGY_REMINE.equals(riStrategy) && !STRATEGY_HYBRID.equals(riStrategy)) {
            throw new IllegalArgumentException("Invalid ri_strategy: " + riStrategy);
        }

        // Step 1: Update threshold if requested and record baseline active count.
        if (deltaNew != null) {
            state.delta = deltaNew;
        }
        int oldActive = Math.max(1, state.activeCount);

        // Step 2: Process soft deletions (tombstones) and remove them from SRI inverted indices.
        int delCount = 0;
        if (deletedIndices != null) {
            for (int idx : deletedIndices) {
                if (idx < 0 || idx >= state.sanitizedDb.size()) {
                    continue;
                }
                List<String> txSan = state.sanitizedDb.get(idx);
                if (!txSan.isEmpty()) {
                    Set<String> txSet = new HashSet<>(txSan);
                    for (String item : txSet) {
                        for (ItemsetKey sk : state.itemToSris.getOrDefault(item, List.of())) {
                            if (state.tidSet.get(sk).remove(idx)) {
                                state.supports.put(sk, state.supports.get(sk) - 1);
                            }
                        }
                    }
                }
                if (!state.origDb.get(idx).isEmpty()) {
                    state.activeCount--;
                }
                state.origDb.set(idx, new ArrayList<>());
                state.sanitizedDb.set(idx, new ArrayList<>());
                state.rareCounts.put(idx, 0.0);
                delCount++;
            }
        }

        // Step 3: Append new transactions and incrementally insert them into SRI inverted indices.
        List<Integer> newIndices = new ArrayList<>();
        if (insertedTxs != null) {
            for (List<String> rawTx : insertedTxs) {
                List<String> tx = ItemsetUtils.deduplicateItems(rawTx);
                if (tx.isEmpty()) {
                    continue;
                }
                int newIdx = state.sanitizedDb.size();
                state.origDb.add(new ArrayList<>(tx));
                state.sanitizedDb.add(new ArrayList<>(tx));
                state.activeCount++;
                newIndices.add(newIdx);

                Set<String> txSet = new HashSet<>(tx);
                Set<ItemsetKey> seenSk = new HashSet<>();
                for (String item : txSet) {
                    for (ItemsetKey sk : state.itemToSris.getOrDefault(item, List.of())) {
                        if (seenSk.add(sk) && sk.isSubsetOf(txSet)) {
                            state.tidSet.get(sk).add(newIdx);
                            state.supports.put(sk, state.supports.get(sk) + 1);
                        }
                    }
                }
            }
        }

        // Step 4: Decide whether to re-mine RI(D_new) or keep RI static.
        double changeRatio = (double) (delCount + newIndices.size()) / oldActive;
        int oldRiCount = state.ris.size();
        boolean shouldRemine = state.minFreq != null && state.maxFreq != null
                && (STRATEGY_REMINE.equals(riStrategy)
                || (STRATEGY_HYBRID.equals(riStrategy) && changeRatio > reminingThreshold));
        boolean remined = false;

        if (shouldRemine) {
            remined = true;
            // Step 4a: Re-mine exact rare itemsets from active original transactions.
            Map<ItemsetKey, Integer> newRiMap = RareItemsetMiner.mineRareItemsets(
                    state.getActiveOrigDb(), state.minFreq, state.maxFreq
            );
            state.ris = ItemsetUtils.sortedItemsetList(newRiMap.keySet());
            state.rareKeys = ItemsetUtils.toKeys(state.ris);
            Set<ItemsetKey> sriKeys = new HashSet<>(ItemsetUtils.toKeys(state.sris));
            state.nsris = new ArrayList<>();
            for (List<String> r : state.ris) {
                if (!sriKeys.contains(ItemsetKey.of(r))) {
                    state.nsris.add(r);
                }
            }
            // Step 4b: Recompute Icount and Rcount for all active rows.
            state.icount = "min".equals(state.mode)
                    ? ItemsetUtils.calculateIcountMrcMin(state.ris)
                    : ItemsetUtils.calculateIcountMrcMax(state.ris, state.sris);
            for (int i = 0; i < state.sanitizedDb.size(); i++) {
                if (!state.origDb.get(i).isEmpty()) {
                    state.rareCounts.put(i, ItemsetUtils.computeRcountSingle(state.sanitizedDb.get(i), state.rareKeys));
                } else {
                    state.rareCounts.put(i, 0.0);
                }
            }
        } else {
            // Step 4c: Compute Rcount only for newly inserted transactions.
            for (int newIdx : newIndices) {
                state.rareCounts.put(newIdx, ItemsetUtils.computeRcountSingle(state.sanitizedDb.get(newIdx), state.rareKeys));
            }
        }

        // Step 5: Hide only SRIs whose support currently meets or exceeds delta.
        List<List<String>> affectedSris = collectAffectedSris(state);
        int edits = runMrcOnSris(state, affectedSris);

        UpdateStats stats = new UpdateStats(
                newIndices.size(), delCount, changeRatio, remined,
                oldRiCount, state.ris.size(), affectedSris.size(), edits
        );
        return new UpdateResult(state, state.getActiveSanitizedDb(), stats);
    }

    /**
     * Collects all SRIs whose current support is greater than or equal to {@code state.delta}.
     *
     * @param state persistent incremental state
     * @return list of exposed SRIs requiring hiding
     */
    private List<List<String>> collectAffectedSris(State state) {
        List<List<String>> affected = new ArrayList<>();
        for (List<String> sri : state.sris) {
            if (state.supports.getOrDefault(ItemsetKey.of(sri), 0) >= state.delta) {
                affected.add(sri);
            }
        }
        return affected;
    }

    /**
     * Runs MRC-MIN or MRC-MAX sanitization locally on the given target SRI list.
     *
     * @param state      incremental state to update
     * @param targetSris subset of SRIs currently violating {@code sup < delta}
     * @return number of item deletions executed
     */
    private int runMrcOnSris(State state, List<List<String>> targetSris) {
        int edits = 0;
        for (List<String> sri : targetSris) {
            ItemsetKey sk = ItemsetKey.of(sri);
            while (state.supports.getOrDefault(sk, 0) >= state.delta) {
                Set<Integer> candidates = state.tidSet.get(sk);
                if (candidates == null || candidates.isEmpty()) {
                    break;
                }

                // Step 1: Select victim transaction with smallest Rcount (tie-break: lowest index).
                int victimIdx = ItemsetUtils.selectVictimTransaction(candidates, state.rareCounts);
                List<String> victimTx = state.sanitizedDb.get(victimIdx);

                // Step 2: Select victim item according to MRC-MIN or MRC-MAX rule.
                String itemVic = selectVictimItem(sri, state.icount, state.mode);
                if (!victimTx.contains(itemVic)) {
                    candidates.remove(victimIdx);
                    state.supports.put(sk, candidates.size());
                    continue;
                }

                // Step 3: Delete item, update Rcount, and update affected SRI indices.
                victimTx.remove(itemVic);
                edits++;
                state.rareCounts.put(victimIdx, ItemsetUtils.computeRcountSingle(victimTx, state.rareKeys));

                for (ItemsetKey otherKey : state.itemToSris.getOrDefault(itemVic, List.of())) {
                    Set<Integer> idxSet = state.tidSet.get(otherKey);
                    if (idxSet.remove(victimIdx)) {
                        state.supports.put(otherKey, state.supports.get(otherKey) - 1);
                    }
                }
            }
        }
        return edits;
    }

    /**
     * Selects the victim item inside {@code sri} using either min or max {@code Icount} with deterministic tie-break.
     *
     * @param sri    candidate items in the sensitive rare itemset
     * @param icount current item correlation counts
     * @param mode   {@code "min"} or {@code "max"}
     * @return chosen victim item label
     */
    private String selectVictimItem(List<String> sri, Map<String, Integer> icount, String mode) {
        String bestItem = sri.get(0);
        int bestCount = icount.getOrDefault(bestItem, 0);
        for (int i = 1; i < sri.size(); i++) {
            String it = sri.get(i);
            int cnt = icount.getOrDefault(it, 0);
            boolean better = "min".equals(mode)
                    ? (cnt < bestCount || (cnt == bestCount && it.compareTo(bestItem) < 0))
                    : (cnt > bestCount || (cnt == bestCount && it.compareTo(bestItem) > 0));
            if (better) {
                bestItem = it;
                bestCount = cnt;
            }
        }
        return bestItem;
    }
}
