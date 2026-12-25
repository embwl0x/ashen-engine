import sys

if sys.argv[0] == "-c":                                       # a helper of a film starts here and not in main.py
    from .update import use
    engine = use()
