import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Server class implementing <b>DM-Incremental MRC v2</b>, combining dynamic multi-criteria
 * victim selection ({@link DmMrcAlgorithm} using {@code F_border}) with stateful incremental
 * database updates ({@code static}, {@code remine}, and {@code hybrid} strategies).
 */
public class DmIncrementalMrcAlgorithm {

    /**
     * Persistent state preserving database snapshots, dynamic criteria, and cumulative edits.
     */
    public static class State {
        /** Original transactions aligned by index (empty lists mark soft-deleted rows). */
        public List<List<String>> origDb;

        /** Sanitized transactions aligned by index (empty lists mark soft-deleted rows). */
        public List<List<String>> sanitizedDb;

        /** Current rare itemset list {@code RI}. */
        public List<List<String>> ris;

        /** Canonical rare itemset keys matching {@link #ris}. */
        public List<ItemsetKey> rareKeys;

        /** Current sensitive rare itemset list {@code SRI}. */
        public List<List<String>> sris;

        /** Current non-sensitive rare itemset list {@code NSRI}. */
        public List<List<String>> nsris;

        /** Per-transaction {@code Rcount} map keyed by index. */
        public Map<Integer, Double> rareCounts;

        /** Dynamic item correlation count {@code Icount}. */
        public Map<String, Integer> icount;

        /** Dynamic multi-criteria state ({@code S, N, F_border, E}, indices, supports). */
        public DmMrcAlgorithm.CriteriaState criteria;

        /** Active hiding threshold {@code delta}. */
        public double delta;

        /** Selection mode ({@code score} or {@code pareto}). */
        public String mode;

        /** Weight on normalized NSRI count {@code N_hat}. */
        public double alpha;

        /** Weight on normalized border count {@code F_border_hat}. */
        public double beta;

        /** Weight on normalized 1-item support {@code E_hat}. */
        public double gamma;

        /** Weight on normalized SRI count {@code S_hat} (subtracted). */
        public double lam;

        /** Optional lower relative frequency bound for re-mining. */
        public Double minFreq;

        /** Optional upper relative frequency bound for re-mining. */
        public Double maxFreq;

        /** Count of non-deleted (active) transactions. */
        public int activeCount;

        /** Cumulative item deletions applied since initialization. */
        public int totalEdits;

        /**
         * Constructs a persistent DM-Incremental MRC v2 state.
         *
         * @param origDb      original base database copy
         * @param sanitizedDb sanitized base database
         * @param ris         rare itemsets
         * @param sris        sensitive rare itemsets
         * @param nsris       non-sensitive rare itemsets
         * @param rareCounts  per-transaction {@code Rcount}
         * @param icount      per-item {@code Icount}
         * @param criteria    dynamic criteria state
         * @param delta       hiding threshold
         * @param mode        {@code score} or {@code pareto}
         * @param alpha       weight for {@code N_hat}
         * @param beta        weight for {@code F_border_hat}
         * @param gamma       weight for {@code E_hat}
         * @param lam         weight for {@code -S_hat}
         * @param minFreq     optional lower rare frequency bound
         * @param maxFreq     optional upper rare frequency bound
         */
        public State(
                List<List<String>> origDb,
                List<List<String>> sanitizedDb,
                List<List<String>> ris,
                List<List<String>> sris,
                List<List<String>> nsris,
                Map<Integer, Double> rareCounts,
                Map<String, Integer> icount,
                DmMrcAlgorithm.CriteriaState criteria,
                double delta,
                String mode,
                double alpha,
                double beta,
                double gamma,
                double lam,
                Double minFreq,
                Double maxFreq
        ) {
            this.origDb = origDb;
            this.sanitizedDb = sanitizedDb;
            this.ris = ris;
            this.rareKeys = ItemsetUtils.toKeys(ris);
            this.sris = sris;
            this.nsris = nsris;
            this.rareCounts = rareCounts;
            this.icount = icount;
            this.criteria = criteria;
            this.delta = delta;
            this.mode = mode;
            this.alpha = alpha;
            this.beta = beta;
            this.gamma = gamma;
            this.lam = lam;
            this.minFreq = minFreq;
            this.maxFreq = maxFreq;
            int active = 0;
            for (List<String> tx : origDb) {
                if (!tx.isEmpty()) {
                    active++;
                }
            }
            this.activeCount = active;
            this.totalEdits = 0;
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
     * Statistics returned by a single DM-Incremental delta update.
     *
     * @param inserted     number of inserted non-empty transactions
     * @param deleted      number of deleted transaction indices processed
     * @param changeRatio  fraction {@code (deleted + inserted) / oldActive}
     * @param remined      whether rare itemsets were re-mined during this update
     * @param affectedSris number of exposed SRIs sanitized during this update
     * @param edits        number of item deletions performed during this update
     */
    public record UpdateStats(
            int inserted,
            int deleted,
            double changeRatio,
            boolean remined,
            int affectedSris,
            int edits
    ) {
    }

    /**
     * Result pair returned by {@link #applyDelta}.
     *
     * @param state       updated persistent state
     * @param sanitizedDb active sanitized database view
     * @param stats       update statistics
     */
    public record UpdateResult(State state, List<List<String>> sanitizedDb, UpdateStats stats) {
    }

    /** Selection mode ({@code score} or {@code pareto}). */
    private final String mode;

    /** Weight on normalized NSRI count {@code N_hat}. */
    private final double alpha;

    /** Weight on normalized border count {@code F_border_hat}. */
    private final double beta;

    /** Weight on normalized 1-item support {@code E_hat}. */
    private final double gamma;

    /** Weight on normalized SRI count {@code S_hat} (subtracted). */
    private final double lam;

    /** Border criterion mode ({@code rare_active}, {@code rare_active_all}, or {@code near_delta}). */
    private final String fBorderMode;

    /** Relative margin above {@code delta} used in {@code near_delta} mode. */
    private final double borderMarginRatio;

    /** Flag enforcing strict {@code SRI ⊆ RI} validation on initialization. */
    private final boolean strictValidation;

    /**
     * Constructs a {@code DmIncrementalMrcAlgorithm} using tuned score weights and {@code near_delta} mode.
     *
     * @param alpha             weight for {@code N_hat}
     * @param beta              weight for {@code F_border_hat}
     * @param gamma             weight for {@code E_hat}
     * @param lam               weight for {@code -S_hat}
     * @param fBorderMode       border criterion mode
     * @param borderMarginRatio margin ratio above {@code delta}
     * @param strictValidation  if {@code true}, validates {@code SRI ⊆ RI}
     */
    public DmIncrementalMrcAlgorithm(
            double alpha,
            double beta,
            double gamma,
            double lam,
            String fBorderMode,
            double borderMarginRatio,
            boolean strictValidation
    ) {
        this(DmMrcAlgorithm.MODE_SCORE, alpha, beta, gamma, lam, fBorderMode, borderMarginRatio, strictValidation);
    }

    /**
     * Constructs a {@code DmIncrementalMrcAlgorithm} with full mode and weight configuration.
     *
     * @param mode              {@code score} or {@code pareto}
     * @param alpha             weight for {@code N_hat}
     * @param beta              weight for {@code F_border_hat}
     * @param gamma             weight for {@code E_hat}
     * @param lam               weight for {@code -S_hat}
     * @param fBorderMode       border criterion mode
     * @param borderMarginRatio margin ratio above {@code delta}
     * @param strictValidation  if {@code true}, validates {@code SRI ⊆ RI}
     */
    public DmIncrementalMrcAlgorithm(
            String mode,
            double alpha,
            double beta,
            double gamma,
            double lam,
            String fBorderMode,
            double borderMarginRatio,
            boolean strictValidation
    ) {
        if (!DmMrcAlgorithm.MODE_SCORE.equals(mode) && !DmMrcAlgorithm.MODE_PARETO.equals(mode)) {
            throw new IllegalArgumentException("Invalid DM-Incremental mode: " + mode);
        }
        this.mode = mode;
        this.alpha = alpha;
        this.beta = beta;
        this.gamma = gamma;
        this.lam = lam;
        this.fBorderMode = fBorderMode;
        this.borderMarginRatio = borderMarginRatio;
        this.strictValidation = strictValidation;
    }

    /**
     * Initializes persistent state on the base database and performs initial DM-MRC sanitization.
     *
     * @param database              initial base database {@code D_base}
     * @param rareItemsets          rare itemsets mined from {@code D_base}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 initial hiding threshold
     * @param minFreq               optional lower rare frequency bound
     * @param maxFreq               optional upper rare frequency bound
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
        // Step 1: Validate inputs and copy base database.
        ItemsetUtils.ValidatedInputs validated = ItemsetUtils.validateInputs(
                database, rareItemsets, sensitiveRareItemsets, delta, strictValidation
        );
        List<List<String>> sanDb = validated.cleanDb();
        List<List<String>> origDb = ItemsetUtils.deepCopyDatabase(sanDb);
        List<List<String>> uniqueRis = validated.uniqueRis();
        List<List<String>> uniqueSris = validated.uniqueSris();
        List<List<String>> uniqueNsris = validated.uniqueNsris();

        // Step 2: Precompute Icount, Rcount, and multi-criteria state.
        Map<String, Integer> icount = ItemsetUtils.calculateIcountMrcMin(uniqueRis);
        Map<Integer, Double> rareCounts = ItemsetUtils.precomputeRareCounts(sanDb, ItemsetUtils.toKeys(uniqueRis));
        DmMrcAlgorithm.CriteriaState criteria = DmMrcAlgorithm.initCriteria(
                sanDb, uniqueRis, uniqueSris, uniqueNsris, delta, fBorderMode, borderMarginRatio
        );

        // Step 3: Create state and sanitize all exposed SRIs on D_base.
        State state = new State(
                origDb, sanDb, uniqueRis, uniqueSris, uniqueNsris,
                rareCounts, icount, criteria, delta,
                mode, alpha, beta, gamma, lam, minFreq, maxFreq
        );
        runDmLocalOnSris(state, collectAffectedSris(state));
        return state;
    }

    /**
     * Applies inserted transactions, soft deletions, and/or threshold changes to existing DM-Incremental state.
     *
     * @param state             persistent state to mutate
     * @param insertedTxs       newly appended transactions ({@code ΔD})
     * @param deletedIndices    transaction indices to tombstone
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
        double oldDelta = state.delta;
        if (deltaNew != null) {
            state.delta = deltaNew;
        }
        boolean hasInserts = insertedTxs != null && !insertedTxs.isEmpty();
        boolean hasDeletes = deletedIndices != null && !deletedIndices.isEmpty();
        if (!hasInserts && !hasDeletes && Double.compare(state.delta, oldDelta) == 0) {
            return new UpdateResult(state, state.getActiveSanitizedDb(), new UpdateStats(0, 0, 0.0, false, 0, 0));
        }

        int oldActive = Math.max(1, state.activeCount);
        DmMrcAlgorithm.CriteriaState c = state.criteria;

        // Step 1: Process soft deletions and decrement E, SRI, and NSRI indices/supports.
        int delCount = 0;
        if (hasDeletes) {
            for (int idx : deletedIndices) {
                if (idx < 0 || idx >= state.sanitizedDb.size()) {
                    continue;
                }
                List<String> txSan = state.sanitizedDb.get(idx);
                if (!txSan.isEmpty()) {
                    Set<String> txSet = new HashSet<>(txSan);
                    for (String item : txSet) {
                        c.eSupport.put(item, Math.max(0, c.eSupport.getOrDefault(item, 0) - 1));
                        for (ItemsetKey sk : c.itemToSris.getOrDefault(item, List.of())) {
                            if (c.sriIndex.get(sk).remove(idx)) {
                                c.sriSupports.put(sk, c.sriSupports.get(sk) - 1);
                            }
                        }
                        for (ItemsetKey nk : c.itemToNsris.getOrDefault(item, List.of())) {
                            if (c.nsriIndex.get(nk).remove(idx)) {
                                c.nsriSupports.put(nk, c.nsriSupports.get(nk) - 1);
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

        // Step 2: Append new transactions and update E, SRI, and NSRI indices/supports incrementally.
        List<Integer> newIndices = new ArrayList<>();
        if (hasInserts) {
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
                Set<ItemsetKey> seenNk = new HashSet<>();
                for (String item : txSet) {
                    c.eSupport.merge(item, 1, Integer::sum);
                    for (ItemsetKey sk : c.itemToSris.getOrDefault(item, List.of())) {
                        if (seenSk.add(sk) && sk.isSubsetOf(txSet)) {
                            c.sriIndex.get(sk).add(newIdx);
                            c.sriSupports.put(sk, c.sriSupports.get(sk) + 1);
                        }
                    }
                    for (ItemsetKey nk : c.itemToNsris.getOrDefault(item, List.of())) {
                        if (seenNk.add(nk) && nk.isSubsetOf(txSet)) {
                            c.nsriIndex.get(nk).add(newIdx);
                            c.nsriSupports.put(nk, c.nsriSupports.get(nk) + 1);
                        }
                    }
                }
            }
        }

        // Step 3: Decide whether to re-mine RI(D_new) based on selected strategy.
        double changeRatio = (double) (delCount + newIndices.size()) / oldActive;
        boolean shouldRemine = state.minFreq != null && state.maxFreq != null
                && (IncrementalMrcAlgorithm.STRATEGY_REMINE.equals(riStrategy)
                || (IncrementalMrcAlgorithm.STRATEGY_HYBRID.equals(riStrategy) && changeRatio > reminingThreshold));
        boolean remined = false;

        if (shouldRemine) {
            remined = true;
            // Step 3a: Re-mine rare itemsets over active original transactions.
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
            state.icount = ItemsetUtils.calculateIcountMrcMin(state.ris);

            // Step 3b: Rebuild NSRI inverted index and 1-item support E from sanitized DB.
            Map<String, Set<Integer>> itemTids = ItemsetUtils.buildItemTidSets(state.sanitizedDb);
            ItemsetUtils.IndexBundle nsriBundle = ItemsetUtils.buildIndexFromTids(state.nsris, itemTids);
            Map<String, List<ItemsetKey>> itemToNsris = new HashMap<>();
            for (ItemsetKey nk : nsriBundle.supports().keySet()) {
                for (String it : nk.getItems()) {
                    itemToNsris.computeIfAbsent(it, k -> new ArrayList<>()).add(nk);
                }
            }
            c.nsriIndex = nsriBundle.indexTable();
            c.nsriSupports = nsriBundle.supports();
            c.itemToNsris = itemToNsris;
            c.eSupport = ItemsetUtils.count1ItemSupport(state.sanitizedDb);

            // Step 3c: Recompute Rcount across all active transactions.
            for (int i = 0; i < state.sanitizedDb.size(); i++) {
                if (!state.origDb.get(i).isEmpty()) {
                    state.rareCounts.put(i, ItemsetUtils.computeRcountSingle(state.sanitizedDb.get(i), state.rareKeys));
                } else {
                    state.rareCounts.put(i, 0.0);
                }
            }
        } else {
            // Step 3d: Compute Rcount only for newly inserted rows.
            for (int newIdx : newIndices) {
                state.rareCounts.put(newIdx, ItemsetUtils.computeRcountSingle(state.sanitizedDb.get(newIdx), state.rareKeys));
            }
        }

        // Step 4: Refresh S, N, F_border from current supports and sanitize exposed SRIs.
        DmMrcAlgorithm.recomputeSnfFromSupports(c, state.nsris, state.sris, state.delta);
        List<List<String>> affectedSris = collectAffectedSris(state);
        int edits = runDmLocalOnSris(state, affectedSris);

        UpdateStats stats = new UpdateStats(newIndices.size(), delCount, changeRatio, remined, affectedSris.size(), edits);
        return new UpdateResult(state, state.getActiveSanitizedDb(), stats);
    }

    /**
     * Collects all SRIs whose current support meets or exceeds {@code state.delta}.
     *
     * @param state persistent state
     * @return list of exposed SRIs
     */
    private List<List<String>> collectAffectedSris(State state) {
        List<List<String>> affected = new ArrayList<>();
        for (List<String> sri : state.sris) {
            if (state.criteria.sriSupports.getOrDefault(ItemsetKey.of(sri), 0) >= state.delta) {
                affected.add(sri);
            }
        }
        return affected;
    }

    /**
     * Runs DM-MRC v2 hiding locally on the specified list of exposed SRIs.
     *
     * @param state      persistent state to update
     * @param targetSris subset of SRIs with support {@code >= delta}
     * @return number of item deletions executed
     */
    private int runDmLocalOnSris(State state, List<List<String>> targetSris) {
        DmMrcAlgorithm.CriteriaState c = state.criteria;
        int edits = 0;

        for (List<String> sri : targetSris) {
            ItemsetKey sk = ItemsetKey.of(sri);
            while (c.sriSupports.getOrDefault(sk, 0) >= state.delta) {
                Set<Integer> candidatesTx = c.sriIndex.get(sk);
                if (candidatesTx == null || candidatesTx.isEmpty()) {
                    break;
                }

                // Step 1: Select victim transaction with smallest Rcount.
                int victimIdx = ItemsetUtils.selectVictimTransaction(candidatesTx, state.rareCounts);
                List<String> victimTx = state.sanitizedDb.get(victimIdx);

                // Step 2: Gather candidate items present in both SRI and victim transaction.
                List<String> candItems = new ArrayList<>(sri.size());
                for (String it : sri) {
                    if (victimTx.contains(it)) {
                        candItems.add(it);
                    }
                }
                if (candItems.isEmpty()) {
                    candidatesTx.remove(victimIdx);
                    c.sriSupports.put(sk, candidatesTx.size());
                    continue;
                }

                // Step 3: Select victim item using DM-MRC score or Pareto mode.
                String itemVic = DmMrcAlgorithm.MODE_SCORE.equals(state.mode)
                        ? DmMrcAlgorithm.selectScoreItem(candItems, c.sCount, c.nCount, c.fBorder, c.eSupport,
                        state.alpha, state.beta, state.gamma, state.lam, state.icount)
                        : DmMrcAlgorithm.selectParetoItem(candItems, c.sCount, c.nCount, c.fBorder, c.eSupport, state.icount);

                // Step 4: Remove victim item and dynamically update Rcount and criteria.
                victimTx.remove(itemVic);
                edits++;
                state.totalEdits++;
                state.rareCounts.put(victimIdx, ItemsetUtils.computeRcountSingle(victimTx, state.rareKeys));
                DmMrcAlgorithm.dynamicUpdateState(itemVic, victimIdx, state.delta, c, state.icount, true, true);
            }
        }
        return edits;
    }
}
