from check_gate import main


if __name__ == '__main__':
    import torch
    from fit_gate import examples, train
    torch.set_num_threads(1)
    data = examples(cost_aware=True)
    for seed in range(64001,64004):
        train(seed,*data)
    main(cost_aware=True)
