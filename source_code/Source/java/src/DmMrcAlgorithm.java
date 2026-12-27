import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Set;

/**
 * Server class implementing <b>DM-MRC v2</b> (Dynamic Multi-criteria MRC using {@code F_border}
 * within the rare interval {@code [m, n)}).
 *
 * <p>Supports three {@code F_border} definitions:
 * <ul>
 *   <li>{@code rare_active}: active NSRIs ({@code sup >= delta}) containing item {@code i}.</li>
 *   <li>{@code rare_active_all}: active NSRIs plus active SRIs containing item {@code i}.</li>
 *   <li>{@code near_delta}: NSRIs close to the hiding boundary ({@code delta <= sup < delta*(1+margin)}).</li>
 * </ul>
 * Supports both weighted {@code score} mode and non-dominated {@code pareto} mode, plus
 * Copy-on-Write prepared bundles for fast 108-combination weight grid search.
 */
public class DmMrcAlgorithm {

    /** Mode name selecting weighted linear scoring over normalized criteria. */
    public static final String MODE_SCORE = "score";

    /** Mode name selecting Pareto non-dominated candidate filtering. */
    public static final String MODE_PARETO = "pareto";

    /** {@code F_border} mode counting active NSRIs only. */
    public static final String FB_RARE_ACTIVE = "rare_active";

    /** {@code F_border} mode counting active NSRIs and active SRIs. */
    public static final String FB_RARE_ACTIVE_ALL = "rare_active_all";

    /** {@code F_border} mode counting NSRIs near the lower threshold {@code delta}. */
    public static final String FB_NEAR_DELTA = "near_delta";

    /**
     * Entry stored in the per-SRI lazy min-heap ordered by {@code (rcount, txIndex)}.
     *
     * @param rcount  snapshot of transaction {@code Rcount}
     * @param txIndex transaction index
     */
    private record HeapEntry(double rcount, int txIndex) implements Comparable<HeapEntry> {
        /**
         * Orders entries by {@code rcount} ascending, breaking ties by {@code txIndex} ascending.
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

    /**
     * Mutable state storing dynamic criteria ({@code S, N, F_border, E}) and SRI/NSRI indices.
     */
    public static class CriteriaState {
        /** Active sensitive rare itemset count per item. */
        public Map<String, Integer> sCount;

        /** Active non-sensitive rare itemset count per item. */
        public Map<String, Integer> nCount;

        /** Borderline rare itemset risk count per item. */
        public Map<String, Integer> fBorder;

        /** Current 1-item support count per item. */
        public Map<String, Integer> eSupport;

        /** Inverted index mapping each SRI key to transaction indices containing it. */
        public Map<ItemsetKey, Set<Integer>> sriIndex;

        /** Support map for SRI keys. */
        public Map<ItemsetKey, Integer> sriSupports;

        /** Inverted index mapping each NSRI key to transaction indices containing it. */
        public Map<ItemsetKey, Set<Integer>> nsriIndex;

        /** Support map for NSRI keys. */
        public Map<ItemsetKey, Integer> nsriSupports;

        /** Reverse lookup mapping each item to SRI keys containing it. */
        public Map<String, List<ItemsetKey>> itemToSris;

        /** Reverse lookup mapping each item to NSRI keys containing it. */
        public Map<String, List<ItemsetKey>> itemToNsris;

        /** Active {@code F_border} computation mode. */
        public String fBorderMode;

        /** Margin ratio defining the near-delta upper bound {@code delta * (1 + ratio)}. */
        public double borderMarginRatio;

        /**
         * Constructs a new criteria state holder.
         *
         * @param sCount            active SRI count per item
         * @param nCount            active NSRI count per item
         * @param fBorder           {@code F_border} count per item
         * @param eSupport          1-item support per item
         * @param sriIndex          SRI inverted index
         * @param sriSupports       SRI supports
         * @param nsriIndex         NSRI inverted index
         * @param nsriSupports      NSRI supports
         * @param itemToSris        item-to-SRIs reverse lookup
         * @param itemToNsris       item-to-NSRIs reverse lookup
         * @param fBorderMode       border criterion mode
         * @param borderMarginRatio near-delta margin ratio
         */
        public CriteriaState(
                Map<String, Integer> sCount,
                Map<String, Integer> nCount,
                Map<String, Integer> fBorder,
                Map<String, Integer> eSupport,
                Map<ItemsetKey, Set<Integer>> sriIndex,
                Map<ItemsetKey, Integer> sriSupports,
                Map<ItemsetKey, Set<Integer>> nsriIndex,
                Map<ItemsetKey, Integer> nsriSupports,
                Map<String, List<ItemsetKey>> itemToSris,
                Map<String, List<ItemsetKey>> itemToNsris,
                String fBorderMode,
                double borderMarginRatio
        ) {
            this.sCount = sCount;
            this.nCount = nCount;
            this.fBorder = fBorder;
            this.eSupport = eSupport;
            this.sriIndex = sriIndex;
            this.sriSupports = sriSupports;
            this.nsriIndex = nsriIndex;
            this.nsriSupports = nsriSupports;
            this.itemToSris = itemToSris;
            this.itemToNsris = itemToNsris;
            this.fBorderMode = fBorderMode;
            this.borderMarginRatio = borderMarginRatio;
        }
    }

    /**
     * Reusable preprocessed bundle allowing multiple weight configurations to run with Copy-on-Write.
     */
    public static class PreparedBundle {
        /** Transaction database (shallow-copied when cloned with {@code useCow=true}). */
        public List<List<String>> db;

        /** Flag enabling lazy row copying upon first deletion from a transaction. */
        public boolean useCow;

        /** Deduplicated rare itemsets {@code RI}. */
        public List<List<String>> ris;

        /** Canonical rare itemset keys {@code RI}. */
        public List<ItemsetKey> rareKeys;

        /** Deduplicated sensitive rare itemsets {@code SRI}. */
        public List<List<String>> sris;

        /** Deduplicated non-sensitive rare itemsets {@code NSRI}. */
        public List<List<String>> nsris;

        /** Per-transaction {@code Rcount} map keyed by transaction index. */
        public Map<Integer, Double> rareCounts;

        /** Dynamic {@code Icount} map initialized from {@code RI}. */
        public Map<String, Integer> icount;

        /** Dynamic multi-criteria state object. */
        public CriteriaState state;

        /**
         * Constructs a prepared DM-MRC v2 bundle.
         *
         * @param db         cleaned transaction database
         * @param useCow     whether copy-on-write row cloning is enabled
         * @param ris        deduplicated RI list
         * @param sris       deduplicated SRI list
         * @param nsris      deduplicated NSRI list
         * @param rareCounts precomputed {@code Rcount} map
         * @param icount     precomputed {@code Icount} map
         * @param state      initialized {@link CriteriaState}
         */
        public PreparedBundle(
                List<List<String>> db,
                boolean useCow,
                List<List<String>> ris,
                List<List<String>> sris,
                List<List<String>> nsris,
                Map<Integer, Double> rareCounts,
                Map<String, Integer> icount,
                CriteriaState state
        ) {
            this.db = db;
            this.useCow = useCow;
            this.ris = ris;
            this.rareKeys = ItemsetUtils.toKeys(ris);
            this.sris = sris;
            this.nsris = nsris;
            this.rareCounts = rareCounts;
            this.icount = icount;
            this.state = state;
        }
    }

    /** Active {@code F_border} computation mode. */
    private final String fBorderMode;

    /** Relative margin ratio above {@code delta} for {@code near_delta} mode. */
    private final double borderMarginRatio;

    /** Flag controlling whether {@code SRI ⊆ RI} strict input validation is enforced. */
    private final boolean strictValidation;

    /**
     * Constructs a {@code DmMrcAlgorithm} server instance with default {@code rare_active} mode.
     */
    public DmMrcAlgorithm() {
        this(FB_RARE_ACTIVE, 0.05, true);
    }

    /**
     * Constructs a {@code DmMrcAlgorithm} server instance with explicit border criterion configuration.
     *
     * @param fBorderMode       one of {@code rare_active}, {@code rare_active_all}, or {@code near_delta}
     * @param borderMarginRatio margin ratio above {@code delta} used in {@code near_delta} mode
     * @param strictValidation  if {@code true}, validates {@code SRI ⊆ RI}
     */
    public DmMrcAlgorithm(String fBorderMode, double borderMarginRatio, boolean strictValidation) {
        validateFBorderMode(fBorderMode);
        this.fBorderMode = fBorderMode;
        this.borderMarginRatio = borderMarginRatio;
        this.strictValidation = strictValidation;
    }

    /**
     * Runs DM-MRC v2 in weighted {@code score} mode.
     *
     * @param database              original database {@code D}
     * @param rareItemsets          rare itemsets {@code RI}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 hiding threshold {@code delta}
     * @param alpha                 weight for normalized NSRI count {@code N_hat}
     * @param beta                  weight for normalized border count {@code F_border_hat}
     * @param gamma                 weight for normalized 1-item support {@code E_hat}
     * @param lam                   reward weight for normalized SRI count {@code S_hat}
     * @return sanitized database {@code D'}
     */
    public List<List<String>> sanitizeScore(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta,
            double alpha,
            double beta,
            double gamma,
            double lam
    ) {
        PreparedBundle bundle = prepare(database, rareItemsets, sensitiveRareItemsets, delta, fBorderMode, borderMarginRatio, strictValidation);
        return runFromPrepared(bundle, delta, MODE_SCORE, alpha, beta, gamma, lam, true);
    }

    /**
     * Runs DM-MRC v2 in non-dominated {@code pareto} mode.
     *
     * @param database              original database {@code D}
     * @param rareItemsets          rare itemsets {@code RI}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 hiding threshold {@code delta}
     * @return sanitized database {@code D'}
     */
    public List<List<String>> sanitizePareto(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta
    ) {
        PreparedBundle bundle = prepare(database, rareItemsets, sensitiveRareItemsets, delta, fBorderMode, borderMarginRatio, strictValidation);
        return runFromPrepared(bundle, delta, MODE_PARETO, 1.0, 1.0, 1.0, 1.0, true);
    }

    /**
     * Initializes the four dynamic criteria {@code (S, N, F_border, E)} and SRI/NSRI indices.
     *
     * @param database          cleaned transaction database
     * @param uniqueRis         deduplicated RI list
     * @param uniqueSris        deduplicated SRI list
     * @param uniqueNsris       deduplicated NSRI list
     * @param delta             hiding threshold
     * @param fBorderMode       border mode ({@code rare_active}, {@code rare_active_all}, {@code near_delta})
     * @param borderMarginRatio margin ratio above {@code delta} for {@code near_delta}
     * @return initialized {@link CriteriaState}
     */
    public static CriteriaState initCriteria(
            List<List<String>> database,
            List<List<String>> uniqueRis,
            List<List<String>> uniqueSris,
            List<List<String>> uniqueNsris,
            double delta,
            String fBorderMode,
            double borderMarginRatio
    ) {
        validateFBorderMode(fBorderMode);

        // Step 1: Build inverted item TID sets and derive SRI/NSRI index tables and supports.
        Map<String, Set<Integer>> itemTids = ItemsetUtils.buildItemTidSets(database);
        ItemsetUtils.IndexBundle sriBundle = ItemsetUtils.buildIndexFromTids(uniqueSris, itemTids);
        ItemsetUtils.IndexBundle nsriBundle = ItemsetUtils.buildIndexFromTids(uniqueNsris, itemTids);
        Map<ItemsetKey, Set<Integer>> sriIndex = sriBundle.indexTable();
        Map<ItemsetKey, Integer> sriSupports = sriBundle.supports();
        Map<ItemsetKey, Set<Integer>> nsriIndex = nsriBundle.indexTable();
        Map<ItemsetKey, Integer> nsriSupports = nsriBundle.supports();

        // Step 2: Populate S[i] and reverse lookup item -> SRIs.
        Map<String, Integer> sCount = new HashMap<>();
        Map<String, List<ItemsetKey>> itemToSris = new HashMap<>();
        for (Map.Entry<ItemsetKey, Integer> e : sriSupports.entrySet()) {
            ItemsetKey sk = e.getKey();
            int sup = e.getValue();
            for (String item : sk.getItems()) {
                itemToSris.computeIfAbsent(item, k -> new ArrayList<>()).add(sk);
                if (sup >= delta) {
                    sCount.merge(item, 1, Integer::sum);
                }
            }
        }

        // Step 3: Populate N[i] and reverse lookup item -> NSRIs.
        Map<String, Integer> nCount = new HashMap<>();
        Map<String, List<ItemsetKey>> itemToNsris = new HashMap<>();
        for (Map.Entry<ItemsetKey, Integer> e : nsriSupports.entrySet()) {
            ItemsetKey nk = e.getKey();
            int sup = e.getValue();
            for (String item : nk.getItems()) {
                itemToNsris.computeIfAbsent(item, k -> new ArrayList<>()).add(nk);
                if (sup >= delta) {
                    nCount.merge(item, 1, Integer::sum);
                }
            }
        }

        // Step 4: Populate F_border[i] according to selected mode.
        Map<String, Integer> fBorder = computeFBorderByMode(
                uniqueNsris, nsriSupports, uniqueSris, sriSupports, delta, fBorderMode, borderMarginRatio
        );

        // Step 5: Compute 1-item supports E[i].
        Map<String, Integer> eSupport = ItemsetUtils.count1ItemSupport(database);

        return new CriteriaState(
                sCount, nCount, fBorder, eSupport,
                sriIndex, sriSupports, nsriIndex, nsriSupports,
                itemToSris, itemToNsris, fBorderMode, borderMarginRatio
        );
    }

    /**
     * Recomputes {@code S}, {@code N}, and {@code F_border} directly from current support maps.
     *
     * @param criteria    criteria state to refresh
     * @param uniqueNsris current deduplicated NSRI list
     * @param uniqueSris  current deduplicated SRI list
     * @param delta       current hiding threshold
     */
    public static void recomputeSnfFromSupports(
            CriteriaState criteria,
            List<List<String>> uniqueNsris,
            List<List<String>> uniqueSris,
            double delta
    ) {
        Map<String, Integer> sCount = new HashMap<>();
        for (Map.Entry<ItemsetKey, Integer> e : criteria.sriSupports.entrySet()) {
            if (e.getValue() >= delta) {
                for (String item : e.getKey().getItems()) {
                    sCount.merge(item, 1, Integer::sum);
                }
            }
        }
        Map<String, Integer> nCount = new HashMap<>();
        for (Map.Entry<ItemsetKey, Integer> e : criteria.nsriSupports.entrySet()) {
            if (e.getValue() >= delta) {
                for (String item : e.getKey().getItems()) {
                    nCount.merge(item, 1, Integer::sum);
                }
            }
        }
        Map<String, Integer> fBorder = computeFBorderByMode(
                uniqueNsris, criteria.nsriSupports, uniqueSris, criteria.sriSupports,
                delta, criteria.fBorderMode, criteria.borderMarginRatio
        );
        criteria.sCount = sCount;
        criteria.nCount = nCount;
        criteria.fBorder = fBorder;
    }

    /**
     * Performs one-time preprocessing so multiple weight combinations can execute efficiently.
     *
     * @param database              original database {@code D}
     * @param rareItemsets          rare itemsets {@code RI}
     * @param sensitiveRareItemsets sensitive rare itemsets {@code SRI}
     * @param delta                 hiding threshold
     * @param fBorderMode           border criterion mode
     * @param borderMarginRatio     margin ratio for {@code near_delta} mode
     * @param strictValidation      whether to enforce {@code SRI ⊆ RI}
     * @return reusable {@link PreparedBundle}
     */
    public static PreparedBundle prepare(
            List<List<String>> database,
            List<List<String>> rareItemsets,
            List<List<String>> sensitiveRareItemsets,
            double delta,
            String fBorderMode,
            double borderMarginRatio,
            boolean strictValidation
    ) {
        // Step 1: Validate and deduplicate inputs.
        ItemsetUtils.ValidatedInputs validated = ItemsetUtils.validateInputs(
                database, rareItemsets, sensitiveRareItemsets, delta, strictValidation
        );
        List<List<String>> sanDb = validated.cleanDb();
        List<List<String>> uniqueRis = validated.uniqueRis();
        List<List<String>> uniqueSris = validated.uniqueSris();
        List<List<String>> uniqueNsris = validated.uniqueNsris();

        // Step 2: Precompute Icount, Rcount, and multi-criteria state.
        List<ItemsetKey> rareKeys = ItemsetUtils.toKeys(uniqueRis);
        Map<String, Integer> icount = ItemsetUtils.calculateIcountMrcMin(uniqueRis);
        Map<Integer, Double> rareCounts = ItemsetUtils.precomputeRareCounts(sanDb, rareKeys);
        CriteriaState state = initCriteria(sanDb, uniqueRis, uniqueSris, uniqueNsris, delta, fBorderMode, borderMarginRatio);
        return new PreparedBundle(sanDb, false, uniqueRis, uniqueSris, uniqueNsris, rareCounts, icount, state);
    }

    /**
     * Clones a prepared bundle using a shallow database list with Copy-on-Write row cloning.
     *
     * @param base preprocessed base bundle (must not be mutated after cloning)
     * @return independent clone safe for running a new weight combination
     */
    public static PreparedBundle clonePrepared(PreparedBundle base) {
        CriteriaState s = base.state;
        Map<ItemsetKey, Set<Integer>> sriIndexCopy = new LinkedHashMap<>(s.sriIndex.size() * 2);
        for (Map.Entry<ItemsetKey, Set<Integer>> e : s.sriIndex.entrySet()) {
            sriIndexCopy.put(e.getKey(), new HashSet<>(e.getValue()));
        }
        Map<ItemsetKey, Set<Integer>> nsriIndexCopy = new LinkedHashMap<>(s.nsriIndex.size() * 2);
        for (Map.Entry<ItemsetKey, Set<Integer>> e : s.nsriIndex.entrySet()) {
            nsriIndexCopy.put(e.getKey(), new HashSet<>(e.getValue()));
        }
        CriteriaState stateCopy = new CriteriaState(
                new HashMap<>(s.sCount),
                new HashMap<>(s.nCount),
                new HashMap<>(s.fBorder),
                new HashMap<>(s.eSupport),
                sriIndexCopy,
                new LinkedHashMap<>(s.sriSupports),
                nsriIndexCopy,
                new LinkedHashMap<>(s.nsriSupports),
                s.itemToSris,
                s.itemToNsris,
                s.fBorderMode,
                s.borderMarginRatio
        );
        return new PreparedBundle(
                new ArrayList<>(base.db),
                true,
                base.ris,
                base.sris,
                base.nsris,
                new HashMap<>(base.rareCounts),
                new HashMap<>(base.icount),
                stateCopy
        );
    }

    /**
     * Executes DM-MRC v2 hiding on a prepared bundle using Lazy Min-Heap victim selection.
     *
     * @param bundle  prepared or cloned bundle
     * @param delta   hiding threshold
     * @param mode    {@code score} or {@code pareto}
     * @param alpha   weight for {@code N_hat}
     * @param beta    weight for {@code F_border_hat}
     * @param gamma   weight for {@code E_hat}
     * @param lam     weight for {@code -S_hat}
     * @param dynamic if {@code true}, updates criteria and {@code Icount} after each deletion
     * @return sanitized database {@code D'}
     */
    public static List<List<String>> runFromPrepared(
            PreparedBundle bundle,
            double delta,
            String mode,
            double alpha,
            double beta,
            double gamma,
            double lam,
            boolean dynamic
    ) {
        if (!MODE_SCORE.equals(mode) && !MODE_PARETO.equals(mode)) {
            throw new IllegalArgumentException("Invalid DM-MRC mode: " + mode);
        }

        List<List<String>> sanDb = bundle.db;
        List<ItemsetKey> rareKeys = bundle.rareKeys;
        List<List<String>> uniqueSris = bundle.sris;
        Map<Integer, Double> rareCounts = bundle.rareCounts;
        Map<String, Integer> icount = bundle.icount;
        CriteriaState state = bundle.state;
        Set<Integer> copiedIndices = bundle.useCow ? new HashSet<>() : null;

        // Step 1: Initialize one lazy min-heap per SRI for O(log N) victim retrieval.
        Map<ItemsetKey, PriorityQueue<HeapEntry>> sriHeaps = new HashMap<>(uniqueSris.size() * 2);
        for (List<String> sri : uniqueSris) {
            ItemsetKey sk = ItemsetKey.of(sri);
            Set<Integer> idxSet = state.sriIndex.getOrDefault(sk, Set.of());
            PriorityQueue<HeapEntry> pq = new PriorityQueue<>(Math.max(1, idxSet.size()));
            for (int txIdx : idxSet) {
                pq.add(new HeapEntry(rareCounts.getOrDefault(txIdx, 0.0), txIdx));
            }
            sriHeaps.put(sk, pq);
        }

        // Step 2: Process each SRI until its support drops strictly below delta.
        for (List<String> sri : uniqueSris) {
            ItemsetKey sriKey = ItemsetKey.of(sri);
            PriorityQueue<HeapEntry> heap = sriHeaps.get(sriKey);

            while (state.sriSupports.getOrDefault(sriKey, 0) >= delta) {
                Set<Integer> candidatesTx = state.sriIndex.get(sriKey);
                if (candidatesTx == null || candidatesTx.isEmpty()) {
                    break;
                }

                // Step 2a: Retrieve victim transaction with smallest valid Rcount.
                int victimIdx = -1;
                while (!heap.isEmpty()) {
                    HeapEntry entry = heap.poll();
                    if (candidatesTx.contains(entry.txIndex())
                            && Double.compare(entry.rcount(), rareCounts.getOrDefault(entry.txIndex(), 0.0)) == 0) {
                        victimIdx = entry.txIndex();
                        break;
                    }
                }
                if (victimIdx == -1) {
                    victimIdx = ItemsetUtils.selectVictimTransaction(candidatesTx, rareCounts);
                }

                // Step 2b: Gather candidate items belonging to both the SRI and the victim transaction.
                List<String> victimTx = sanDb.get(victimIdx);
                List<String> candItems = new ArrayList<>(sri.size());
                for (String it : sri) {
                    if (victimTx.contains(it)) {
                        candItems.add(it);
                    }
                }
                if (candItems.isEmpty()) {
                    candidatesTx.remove(victimIdx);
                    state.sriSupports.put(sriKey, candidatesTx.size());
                    continue;
                }

                // Step 2c: Select victim item via weighted score or Pareto frontier.
                String itemVic = MODE_SCORE.equals(mode)
                        ? selectScoreItem(candItems, state.sCount, state.nCount, state.fBorder, state.eSupport, alpha, beta, gamma, lam, icount)
                        : selectParetoItem(candItems, state.sCount, state.nCount, state.fBorder, state.eSupport, icount);

                // Step 2d: Apply Copy-on-Write if enabled, then delete itemVic.
                if (bundle.useCow && copiedIndices.add(victimIdx)) {
                    victimTx = new ArrayList<>(victimTx);
                    sanDb.set(victimIdx, victimTx);
                }
                victimTx.remove(itemVic);

                // Step 2e: Recompute Rcount for the modified transaction.
                double newRc = ItemsetUtils.computeRcountSingle(victimTx, rareKeys);
                rareCounts.put(victimIdx, newRc);

                // Step 2f: Update S, N, F_border, E, Icount, and inverted indices dynamically.
                dynamicUpdateState(itemVic, victimIdx, delta, state, icount, dynamic, dynamic);

                // Step 2g: Push updated Rcount lazily into heaps of SRIs still containing victimIdx.
                for (Map.Entry<ItemsetKey, Set<Integer>> e : state.sriIndex.entrySet()) {
                    if (e.getValue().contains(victimIdx)) {
                        sriHeaps.get(e.getKey()).add(new HeapEntry(newRc, victimIdx));
                    }
                }
            }
        }
        return sanDb;
    }

    /**
     * Selects the victim item minimizing {@code alpha*N_hat + beta*F_border_hat + gamma*E_hat - lam*S_hat}.
     * Tie-breaking uses {@code (icount[i], item)}.
     *
     * @param candidates candidate items in the intersection of SRI and victim transaction
     * @param sCount     active SRI count map
     * @param nCount     active NSRI count map
     * @param fBorder    borderline rare itemset count map
     * @param eSupport   1-item support map
     * @param alpha      weight on normalized {@code N}
     * @param beta       weight on normalized {@code F_border}
     * @param gamma      weight on normalized {@code E}
     * @param lam        weight on normalized {@code S} (subtracted)
     * @param icount     tie-breaking item correlation count map
     * @return chosen victim item label
     */
    public static String selectScoreItem(
            List<String> candidates,
            Map<String, Integer> sCount,
            Map<String, Integer> nCount,
            Map<String, Integer> fBorder,
            Map<String, Integer> eSupport,
            double alpha,
            double beta,
            double gamma,
            double lam,
            Map<String, Integer> icount
    ) {
        // Step 1: Fast path when only one candidate item exists.
        if (candidates.size() == 1) {
            return candidates.get(0);
        }

        // Step 2: Min-max normalize all four criteria over the candidate set.
        Map<String, Double> rawS = new HashMap<>();
        Map<String, Double> rawN = new HashMap<>();
        Map<String, Double> rawF = new HashMap<>();
        Map<String, Double> rawE = new HashMap<>();
        for (String it : candidates) {
            rawS.put(it, (double) sCount.getOrDefault(it, 0));
            rawN.put(it, (double) nCount.getOrDefault(it, 0));
            rawF.put(it, (double) fBorder.getOrDefault(it, 0));
            rawE.put(it, (double) eSupport.getOrDefault(it, 0));
        }
        Map<String, Double> sHat = ItemsetUtils.normalizeMinMax(rawS);
        Map<String, Double> nHat = ItemsetUtils.normalizeMinMax(rawN);
        Map<String, Double> fHat = ItemsetUtils.normalizeMinMax(rawF);
        Map<String, Double> eHat = ItemsetUtils.normalizeMinMax(rawE);

        // Step 3: Select item minimizing (score, icount, item).
        String bestItem = candidates.get(0);
        double bestScore = alpha * nHat.get(bestItem) + beta * fHat.get(bestItem)
                + gamma * eHat.get(bestItem) - lam * sHat.get(bestItem);
        int bestIc = icount != null ? icount.getOrDefault(bestItem, 0) : 0;

        for (int i = 1; i < candidates.size(); i++) {
            String it = candidates.get(i);
            double score = alpha * nHat.get(it) + beta * fHat.get(it)
                    + gamma * eHat.get(it) - lam * sHat.get(it);
            int ic = icount != null ? icount.getOrDefault(it, 0) : 0;
            int cmpScore = Double.compare(score, bestScore);
            if (cmpScore < 0
                    || (cmpScore == 0 && ic < bestIc)
                    || (cmpScore == 0 && ic == bestIc && it.compareTo(bestItem) < 0)) {
                bestItem = it;
                bestScore = score;
                bestIc = ic;
            }
        }
        return bestItem;
    }

    /**
     * Selects the victim item from the Pareto non-dominated frontier minimizing {@code (N, F_border, E, -S)}.
     * Ties within the frontier are broken by {@code (icount[i], item)}.
     *
     * @param candidates candidate items
     * @param sCount     active SRI count map
     * @param nCount     active NSRI count map
     * @param fBorder    borderline rare itemset count map
     * @param eSupport   1-item support map
     * @param icount     tie-breaking item correlation count map
     * @return chosen victim item label
     */
    public static String selectParetoItem(
            List<String> candidates,
            Map<String, Integer> sCount,
            Map<String, Integer> nCount,
            Map<String, Integer> fBorder,
            Map<String, Integer> eSupport,
            Map<String, Integer> icount
    ) {
        if (candidates.size() == 1) {
            return candidates.get(0);
        }
        // Step 1: Extract non-dominated frontier under objective vector (N, F_border, E, -S).
        List<String> frontier = new ArrayList<>();
        for (String i : candidates) {
            int ni = nCount.getOrDefault(i, 0);
            int fi = fBorder.getOrDefault(i, 0);
            int ei = eSupport.getOrDefault(i, 0);
            int si = sCount.getOrDefault(i, 0);
            boolean dominated = false;
            for (String j : candidates) {
                if (i.equals(j)) {
                    continue;
                }
                int nj = nCount.getOrDefault(j, 0);
                int fj = fBorder.getOrDefault(j, 0);
                int ej = eSupport.getOrDefault(j, 0);
                int sj = sCount.getOrDefault(j, 0);
                if (nj <= ni && fj <= fi && ej <= ei && sj >= si
                        && (nj < ni || fj < fi || ej < ei || sj > si)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                frontier.add(i);
            }
        }
        // Step 2: Return unique frontier member or break ties via (icount, item).
        if (frontier.size() == 1) {
            return frontier.get(0);
        }
        String bestItem = frontier.get(0);
        int bestIc = icount.getOrDefault(bestItem, 0);
        for (int i = 1; i < frontier.size(); i++) {
            String it = frontier.get(i);
            int ic = icount.getOrDefault(it, 0);
            if (ic < bestIc || (ic == bestIc && it.compareTo(bestItem) < 0)) {
                bestItem = it;
                bestIc = ic;
            }
        }
        return bestItem;
    }

    /**
     * Incrementally updates {@code S, N, F_border, E, Icount}, and inverted indices after deleting
     * {@code itemVic} from transaction {@code victimIdx}.
     *
     * @param itemVic         deleted item label
     * @param victimIdx       transaction index modified
     * @param delta           active hiding threshold
     * @param state           dynamic criteria state to mutate
     * @param icount          dynamic {@code Icount} map to mutate
     * @param dynamicCriteria whether to update {@code S, N, F_border, E}
     * @param dynamicIcount   whether to update {@code Icount} when itemsets cross below {@code delta}
     */
    public static void dynamicUpdateState(
            String itemVic,
            int victimIdx,
            double delta,
            CriteriaState state,
            Map<String, Integer> icount,
            boolean dynamicCriteria,
            boolean dynamicIcount
    ) {
        double upperNear = delta * (1.0 + state.borderMarginRatio);

        // Step 1: Decrement 1-item support E[itemVic].
        if (dynamicCriteria) {
            state.eSupport.put(itemVic, Math.max(0, state.eSupport.getOrDefault(itemVic, 0) - 1));
        }

        // Step 2: Update all SRIs containing itemVic.
        for (ItemsetKey sriKey : state.itemToSris.getOrDefault(itemVic, List.of())) {
            Set<Integer> idxSet = state.sriIndex.get(sriKey);
            if (idxSet.remove(victimIdx)) {
                int prevSup = state.sriSupports.get(sriKey);
                int newSup = prevSup - 1;
                state.sriSupports.put(sriKey, newSup);
                if (prevSup >= delta && delta > newSup) {
                    for (String it : sriKey.getItems()) {
                        if (dynamicCriteria) {
                            state.sCount.put(it, Math.max(0, state.sCount.getOrDefault(it, 0) - 1));
                            if (FB_RARE_ACTIVE_ALL.equals(state.fBorderMode)) {
                                state.fBorder.put(it, Math.max(0, state.fBorder.getOrDefault(it, 0) - 1));
                            }
                        }
                        if (dynamicIcount) {
                            icount.put(it, Math.max(0, icount.getOrDefault(it, 0) - 1));
                        }
                    }
                }
            }
        }

        // Step 3: Update all NSRIs containing itemVic, including near-delta window transitions.
        for (ItemsetKey nsriKey : state.itemToNsris.getOrDefault(itemVic, List.of())) {
            Set<Integer> idxSet = state.nsriIndex.get(nsriKey);
            if (idxSet.remove(victimIdx)) {
                int prevSup = state.nsriSupports.get(nsriKey);
                int newSup = prevSup - 1;
                state.nsriSupports.put(nsriKey, newSup);

                if (dynamicCriteria && FB_NEAR_DELTA.equals(state.fBorderMode)) {
                    boolean wasNear = delta <= prevSup && prevSup < upperNear;
                    boolean nowNear = delta <= newSup && newSup < upperNear;
                    if (!wasNear && nowNear) {
                        for (String it : nsriKey.getItems()) {
                            state.fBorder.merge(it, 1, Integer::sum);
                        }
                    } else if (wasNear && !nowNear) {
                        for (String it : nsriKey.getItems()) {
                            state.fBorder.put(it, Math.max(0, state.fBorder.getOrDefault(it, 0) - 1));
                        }
                    }
                }

                if (prevSup >= delta && delta > newSup) {
                    for (String it : nsriKey.getItems()) {
                        if (dynamicCriteria) {
                            state.nCount.put(it, Math.max(0, state.nCount.getOrDefault(it, 0) - 1));
                            if (FB_RARE_ACTIVE.equals(state.fBorderMode) || FB_RARE_ACTIVE_ALL.equals(state.fBorderMode)) {
                                state.fBorder.put(it, Math.max(0, state.fBorder.getOrDefault(it, 0) - 1));
                            }
                        }
                        if (dynamicIcount) {
                            icount.put(it, Math.max(0, icount.getOrDefault(it, 0) - 1));
                        }
                    }
                }
            }
        }
    }

    /**
     * Computes {@code F_border} according to the specified border mode.
     *
     * @param uniqueNsris       deduplicated NSRI list
     * @param nsriSupports      NSRI support map
     * @param uniqueSris        deduplicated SRI list
     * @param sriSupports       SRI support map
     * @param delta             hiding threshold
     * @param fBorderMode       border criterion mode
     * @param borderMarginRatio margin ratio for {@code near_delta}
     * @return computed {@code F_border} map
     */
    private static Map<String, Integer> computeFBorderByMode(
            List<List<String>> uniqueNsris,
            Map<ItemsetKey, Integer> nsriSupports,
            List<List<String>> uniqueSris,
            Map<ItemsetKey, Integer> sriSupports,
            double delta,
            String fBorderMode,
            double borderMarginRatio
    ) {
        if (FB_RARE_ACTIVE.equals(fBorderMode)) {
            return ItemsetUtils.computeFBorder(uniqueNsris, nsriSupports, delta, uniqueSris, sriSupports, false);
        } else if (FB_RARE_ACTIVE_ALL.equals(fBorderMode)) {
            return ItemsetUtils.computeFBorder(uniqueNsris, nsriSupports, delta, uniqueSris, sriSupports, true);
        } else {
            double upperNear = delta * (1.0 + borderMarginRatio);
            Map<String, Integer> fBorder = new HashMap<>();
            for (Map.Entry<ItemsetKey, Integer> e : nsriSupports.entrySet()) {
                int sup = e.getValue();
                if (delta <= sup && sup < upperNear) {
                    for (String it : e.getKey().getItems()) {
                        fBorder.merge(it, 1, Integer::sum);
                    }
                }
            }
            return fBorder;
        }
    }

    /**
     * Validates that a border mode string matches one of the three supported constants.
     *
     * @param mode border mode string to check
     * @throws IllegalArgumentException if {@code mode} is unsupported
     */
    private static void validateFBorderMode(String mode) {
        if (!FB_RARE_ACTIVE.equals(mode) && !FB_RARE_ACTIVE_ALL.equals(mode) && !FB_NEAR_DELTA.equals(mode)) {
            throw new IllegalArgumentException("Invalid f_border_mode: " + mode);
        }
    }
}
