# Turkish query processing and controlled expansion

The original query remains an immutable field. The normalized view applies NFKC, Turkish I/İ mapping and whitespace collapse. It preserves punctuation and numerical expressions. Recognized structures include direct and ordinal MADDE references, GEÇİCİ and EK, paragraph ordinals, clause letters, selected document-type mentions and Kırıkkale University aliases.

The experimental expansion dictionary appends controlled abbreviation, terminology and inflection variants. ÖİDB can add its full expansion, intibak can add ders eşleştirme and müracaat can add başvuru. It retains the full normalized expression and all numbers. It does not add variants when the limited negation detector recognizes a prohibition, exception or negated form. This deliberately avoids replacing protected expressions and minimizes drift. Unrecognized morphology and negation remain limitations.

The original and expanded fields are available independently. The comparison changes this single factor. Expansion is disabled by default. No rewriting service or language model is called. Ground truth was left frozen.
