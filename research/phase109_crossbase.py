"""Clean, unoccluded comparison on new fixtures, with the Span controller unchanged."""
from phase109_floorbase import fresh
from phase109_span import worker

if __name__=='__main__':
    fresh(worker)
