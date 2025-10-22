from acegen_vocabulary.base import BaseTokenizer, BaseVocabulary
from acegen_vocabulary.tokenizers import (
    AISTokenizer,
    AsciiSMILESTokenizer,
    DeepSMILESTokenizer,
    SAFETokenizer,
    SELFIESTokenizer,
    SMILESTokenizerChEMBL,
    SMILESTokenizerEnamine,
    SMILESTokenizerGuacaMol,
)
from acegen_vocabulary.vocabulary import Vocabulary

tokenizer_options = {
    "AISTokenizer": AISTokenizer,
    "DeepSMILESTokenizer": DeepSMILESTokenizer,
    "SAFETokenizer": SAFETokenizer,
    "SELFIESTokenizer": SELFIESTokenizer,
    "SMILESTokenizerChEMBL": SMILESTokenizerChEMBL,
    "SMILESTokenizerEnamine": SMILESTokenizerEnamine,
    "SMILESTokenizerGuacaMol": SMILESTokenizerGuacaMol,
    "AsciiSMILESTokenizer": AsciiSMILESTokenizer,
}