def summarize_metrics(metrics: dict):
    for k,v in metrics.items():
        print(k)
        for m,val in v.items():
            print(f"  {m}: {val}")
