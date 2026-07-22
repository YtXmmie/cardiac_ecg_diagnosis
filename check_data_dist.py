import h5py

print("=== Test Matched ===")
with h5py.File('D:/AI_Project/cromotex/data/mimic/test_matched.h5', 'r') as f:
    print('Keys:', list(f.keys()))
    if 'labels' in f:
        labels = f['labels'][:]
        names = ['Cardiomegaly', 'Effusion', 'Edema', 'Atelectasis', 'Consolidation']
        for i, n in enumerate(names):
            pos = labels[:,i].sum()
            ratio = labels[:,i].mean()
            print(f'{n}: {pos}/{len(labels)} = {ratio:.2%}')
    if 'ecg' in f:
        print('ECG shape:', f['ecg'].shape)

print("\n=== Train Matched ===")
with h5py.File('D:/AI_Project/cromotex/data/mimic/train_matched.h5', 'r') as f:
    labels = f['labels'][:]
    names = ['Cardiomegaly', 'Effusion', 'Edema', 'Atelectasis', 'Consolidation']
    for i, n in enumerate(names):
        pos = labels[:,i].sum()
        ratio = labels[:,i].mean()
        print(f'{n}: {pos}/{len(labels)} = {ratio:.2%}')
