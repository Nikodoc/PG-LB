CASES=[(f'nodes_{n}',dict(nodes=n,load=.88,duration=1200.,warmup=240.))
       for n in (8,12,16,20,24)]
POLICIES=['P2C','Greedy','UCF-MAS']
