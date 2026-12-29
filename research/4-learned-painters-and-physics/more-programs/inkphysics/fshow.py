import sys,json; sys.path.insert(0,'LABS/inkphysics/code'); import fast
idx,_=fast.pick(int(sys.argv[2]) if len(sys.argv)>2 else 8); [fast.show(list(json.load(open(f)).keys()),idx) for f in sys.argv[1].split(',')]
