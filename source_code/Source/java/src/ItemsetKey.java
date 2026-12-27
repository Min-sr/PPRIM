import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Immutable, order-independent canonical representation of an itemset.
 * Equivalent to Python's {@code frozenset} with deterministic lexicographical ordering.
 */
public final class ItemsetKey implements Comparable<ItemsetKey> {

    /** Sorted, deduplicated list of items belonging to this itemset. */
    private final List<String> items;

    /** Precomputed hash code derived from {@link #items} for fast map/set lookups. */
    private final int cachedHash;

    /**
     * Constructs a canonical {@code ItemsetKey} from an arbitrary collection of item labels.
     * Duplicate items are removed and the remaining items are sorted lexicographically.
     *
     * @param rawItems collection of item labels forming the itemset
     * @throws IllegalArgumentException if {@code rawItems} is {@code null}
     */
    public ItemsetKey(Collection<String> rawItems) {
        // Step 1: Validate input collection is not null.
        if (rawItems == null) {
            throw new IllegalArgumentException("Itemset collection must not be null.");
        }
        // Step 2: Deduplicate items using a LinkedHashSet and sort lexicographically.
        Set<String> unique = new LinkedHashSet<>(rawItems);
        List<String> sorted = new ArrayList<>(unique);
        Collections.sort(sorted);
        // Step 3: Store an unmodifiable copy and cache its hash code.
        this.items = Collections.unmodifiableList(sorted);
        this.cachedHash = this.items.hashCode();
    }

    /**
     * Private constructor taking an already-sorted, unique, unmodifiable list.
     *
     * @param sortedUniqueItems pre-sorted unique item list
     * @param precomputedHash   precomputed hash code of {@code sortedUniqueItems}
     */
    private ItemsetKey(List<String> sortedUniqueItems, int precomputedHash) {
        this.items = sortedUniqueItems;
        this.cachedHash = precomputedHash;
    }

    /**
     * Factory helper that creates an {@code ItemsetKey} from a collection of items.
     *
     * @param rawItems collection of item labels
     * @return canonical {@code ItemsetKey} instance
     */
    public static ItemsetKey of(Collection<String> rawItems) {
        return new ItemsetKey(rawItems);
    }

    /**
     * Creates a new {@code ItemsetKey} representing the union of this itemset and one additional item.
     *
     * @param item item label to add to the itemset
     * @return new canonical {@code ItemsetKey} containing all items of this key plus {@code item}
     */
    public ItemsetKey withItem(String item) {
        // Step 1: Check insertion position using binary search.
        int idx = Collections.binarySearch(this.items, item);
        // Step 2: Return this instance unchanged if the item already exists.
        if (idx >= 0) {
            return this;
        }
        // Step 3: Copy items and insert the new item at the sorted position.
        int insertPos = -(idx + 1);
        List<String> next = new ArrayList<>(this.items.size() + 1);
        next.addAll(this.items.subList(0, insertPos));
        next.add(item);
        next.addAll(this.items.subList(insertPos, this.items.size()));
        List<String> unmod = Collections.unmodifiableList(next);
        return new ItemsetKey(unmod, unmod.hashCode());
    }

    /**
     * Returns the immutable sorted list of items in this itemset.
     *
     * @return unmodifiable list of item labels in ascending lexicographical order
     */
    public List<String> getItems() {
        return items;
    }

    /**
     * Returns the number of distinct items in this itemset.
     *
     * @return cardinality of the itemset
     */
    public int size() {
        return items.size();
    }

    /**
     * Checks whether this itemset contains the specified item.
     *
     * @param item item label to test
     * @return {@code true} if {@code item} is present, {@code false} otherwise
     */
    public boolean contains(String item) {
        return Collections.binarySearch(this.items, item) >= 0;
    }

    /**
     * Checks whether every item in this itemset is contained in the given transaction set.
     *
     * @param transactionSet set of items representing a transaction
     * @return {@code true} if this itemset is a subset of {@code transactionSet}
     */
    public boolean isSubsetOf(Set<String> transactionSet) {
        // Step 1: Fail fast if transaction is strictly smaller than this itemset.
        if (transactionSet.size() < items.size()) {
            return false;
        }
        // Step 2: Verify membership of every item in this itemset.
        for (String it : items) {
            if (!transactionSet.contains(it)) {
                return false;
            }
        }
        return true;
    }

    /**
     * Compares two {@code ItemsetKey} instances lexicographically by their sorted item lists.
     *
     * @param other another {@code ItemsetKey} to compare against
     * @return negative, zero, or positive integer according to lexicographical order
     */
    @Override
    public int compareTo(ItemsetKey other) {
        int minLen = Math.min(this.items.size(), other.items.size());
        for (int i = 0; i < minLen; i++) {
            int cmp = this.items.get(i).compareTo(other.items.get(i));
            if (cmp != 0) {
                return cmp;
            }
        }
        return Integer.compare(this.items.size(), other.items.size());
    }

    /**
     * Checks equality with another object based on identical canonical item lists.
     *
     * @param o object to compare
     * @return {@code true} if {@code o} is an {@code ItemsetKey} with identical items
     */
    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof ItemsetKey that)) {
            return false;
        }
        return this.cachedHash == that.cachedHash && Objects.equals(this.items, that.items);
    }

    /**
     * Returns the cached hash code of this itemset.
     *
     * @return integer hash code
     */
    @Override
    public int hashCode() {
        return cachedHash;
    }

    /**
     * Returns a space-separated string representation of the sorted items.
     *
     * @return formatted itemset string
     */
    @Override
    public String toString() {
        return String.join(" ", items);
    }
}
