import argparse
import requests
import sys

URL = "http://biosig.lab.uq.edu.au/deeppk/api/predict"

def main(args):
    job_id = args.job_id

    params = {
        "job_id": job_id,
    }

    req = requests.get(URL, data=params)

    print(req.json())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Retrieve job results for deep-pk')
    parser.add_argument('job_id', type=str,
                        help='Job identifier code generated upon submission')

    args = parser.parse_args()
    main(args)