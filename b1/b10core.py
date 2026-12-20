"""Constants of the state layer."""
import json


from b1.core import CALM
from b1.prep import OUT

U = CALM


def site10():
    return json.load(open(f'{OUT}/b10_site.json'))
