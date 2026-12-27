from collections import defaultdict
import time


def count_lines(filename):
    count = 0
    with open(filename, 'r') as file:
        for line in file:
            count += 1
    return count


def read_itemsets(file_path):
    data_list = []
    with open(file_path, 'r') as file:
        for line in file:
            items = line.strip().split()
            data_list.append(items)
    return data_list


def precompute_rare_counts(D, RIs):
    rare_count = defaultdict(float)
    for transaction in D:
        count = 0
        for rare_itemset in RIs:
            if set(rare_itemset).issubset(transaction):
                count += 1
        rare_count[tuple(transaction)] = (1+count)/len(transaction)
    return rare_count


def calculate_Icount(RIs, SRIs):
    Icount_dict = defaultdict(int)
    for rk in RIs:
        for il in rk:
            Icount_dict[il] += 1
    for srk in SRIs:
        for ij in srk:
            Icount_dict[ij] += 1
    return Icount_dict


def support(sensitive_rare_itemset, database):
    support_count = defaultdict(int)
    for srk in sensitive_rare_itemset:
        for transaction in database:
            if set(srk).issubset(set(transaction)):
                support_count[tuple(srk)] += 1
    return support_count


def lt_max(database, rare_itemsets, sensitive_rare_itemsets, min_rare_support_threshold):
    # Step 1: Sensitive rare itemsets preprocessing
    item_conflict_count = calculate_Icount(rare_itemsets, sensitive_rare_itemsets)
    trans_rare_counts = precompute_rare_counts(database, rare_itemsets)
    # Step 2: Build index table
    i_table = build_index_table(database, sensitive_rare_itemsets)
    sensi = support(sensitive_rare_itemsets, database)

    # Step 3: Hiding sensitive rare itemsets
    for srk in sensitive_rare_itemsets:
        ds_srk = sensi[tuple(srk)] - min_rare_support_threshold
        while ds_srk >= 0:
            del_value = 0
            projected_db = i_table[tuple(srk)]
            if not projected_db:
                break
            t_vic_idx = min(projected_db, key=lambda x: trans_rare_counts[tuple(database[x])])
            t_vic = database[t_vic_idx]
            i_vic = max(srk, key=lambda item: item_conflict_count[item])

            t_vic.remove(i_vic)

            # Update structures for all sensitive rare itemsets
            i = 0
            while i < len(i_table[tuple(srk)]):
                if t_vic == database[i_table[tuple(srk)][i]]:
                    del_value = i_table[tuple(srk)][i]
                    del i_table[tuple(srk)][i]
                else:
                    i += 1
            for key in i_table.keys():
                if i_vic in key and key != srk:
                    list1 = i_table[key]
                    m = 0
                    while m < len(list1):
                        if list1[m] == del_value:
                            list1.pop(m)
                            sensi[tuple(key)] -= 1
                            # 在这里如果需要退出循环，可以添加 break 语句
                        else:
                            m += 1
            database[t_vic_idx] = t_vic

            ds_srk -= 1

    return database


def build_index_table(database, sensitive_rare_itemsets):
    i_table = {}
    for srk in sensitive_rare_itemsets:
        i_table[tuple(srk)] = [idx for idx, trans in enumerate(database) if set(srk).issubset(set(trans))]
    return i_table


D1 = read_itemsets('../../../PycharmProjects/APO-PPDM/datasets/mushroom_d.txt')
rIs = read_itemsets('../../../PycharmProjects/APO-PPDM/datasets/mushroom_r.txt')
srIs = read_itemsets('../../../PycharmProjects/APO-PPDM/datasets/mushroom_sr.txt')
trans_num = count_lines('../../../PycharmProjects/APO-PPDM/datasets/mushroom_d.txt')
start = time.perf_counter()
san_D = lt_max(D1, rIs, srIs, trans_num * 0.6)
end = time.perf_counter()
runtime = end-start
print(runtime)


def save_dict_to_txt_file(database, file_path):
    with open(file_path, 'w') as file:
        for transaction in database:
            line = ' '.join(map(str, transaction)) + '\n'
            file.write(line)


save_dict_to_txt_file(san_D, 'pprim_RES.txt')
