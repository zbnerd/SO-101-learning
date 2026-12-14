from common import check_cli, emit, quota, run_cli


def main():
    check_cli()
    emit(quota())


if __name__ == "__main__":
    run_cli(main)
