"""9k CPU experiments. Main scene never executes a transport path."""
import sys
import phase09_carry_stability as stability

if __name__ == "__main__":
    if sys.argv[1]=="ramp":
        stability.start()

    if sys.argv[1]=="bins":
        import phase09_carry_bin as bins
        bins.diagnostic(2511000,3,"A")
    if sys.argv[1]=="static":
        stability.series("static_test",range(2521000,2521030),"AE")
        stability.response()
    if sys.argv[1]=="pilot":
        import phase09_carry_check as check
        check.pilot()
    if sys.argv[1]=="validation":
        import phase09_carry_check as check
        check.run(sys.argv[1],*map(int,sys.argv[2:]))
    if sys.argv[1]=="test":
        import phase09_carry_check as check
        check.test()
    if sys.argv[1]=="visibility":
        import phase09_carry_visibility as visibility
        visibility.study()
    if sys.argv[1]=="boundary":
        import phase09_carry_visibility as visibility
        visibility.boundary()
