# Data license and attribution

Beiyu Xu, University of Manchester, makes the newly contributed question rewrites, reviewed answers, evidence annotations, and dataset compilation contributions in Hero Dataset available under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) ([legal text](https://creativecommons.org/licenses/by/4.0/legalcode); SPDX: `CC-BY-4.0`). This grant covers the rights in these contributions; it does not replace the licenses of underlying third-party material.

When redistributing these contributions, retain appropriate attribution, a link to the license, and an indication of changes. Credit Hero Dataset to **Beiyu Xu, University of Manchester**, and retain the upstream attribution below. Repository code is licensed separately under the MIT License in [LICENSE](../LICENSE).

## CompMix and CompMix-IR

Hero Dataset builds on questions and source entries from **CompMix** and **CompMix-IR**:

- **CompMix: A Benchmark for Heterogeneous Question Answering**, by Philipp Christmann, Rishiraj Saha Roy, and Gerhard Weikum. The [official CompMix project](https://qa.mpi-inf.mpg.de/compmix/) declares the benchmark under CC BY 4.0; its [publisher dataset page](https://huggingface.co/datasets/pchristm/CompMix) carries the same license.
- **CompMix-IR**, published by ZhishanQ for **UniHGKR: Unified Instruction-aware Heterogeneous Knowledge Retrievers**, by Dehai Min, Zhiyang Xu, Guilin Qi, Lifu Huang, and Chenyu You. The [publisher's CompMix-IR data card](https://huggingface.co/datasets/ZhishanQ/CompMix-IR/blob/main/README.md) declares CC BY 4.0. See the [official UniHGKR repository](https://github.com/ZhishanQ/UniHGKR) for the upstream resource description.

Hero Dataset selects movies and television-series questions, rewrites and reviews them, verifies and updates answer sets, adds reviewed fine-grained evidence annotations, recovers complete source records, and assembles the evidence pool and its collection annotations. These are modifications and additions to the upstream resources; attribution does not imply endorsement by the original publishers.

## Wikipedia and Wikidata source records

The complete data repository preserves third-party source content and its existing licenses:

- **Wikipedia:** recovered table and infobox content remains subject to the applicable source license, generally [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Wikimedia Enterprise [identifies Wikipedia content as CC BY-SA 4.0](https://enterprise.wikimedia.com/project-data/). Preserve source attribution and applicable notices; modifications of protected text remain subject to the applicable share-alike terms. See the [Wikimedia reuse terms](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use#7._Licensing_of_Content).
- **Wikidata:** structured source data is available under [Creative Commons CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), as stated in the [official Wikidata licensing policy](https://www.wikidata.org/wiki/Wikidata:Licensing). No new restriction is placed on that underlying data.

`evidence_annotations.jsonl` retains available source identities, fixed revisions, and revision URLs in `upstream`, linking each complete record to its source and its contributor history. `gold_units` identify selected evidence positions; QA `evidence_refs` associate them with questions. Source recovery changes the representation into structured JSONL, including table/header/span handling and ordered infobox fields. The CC BY 4.0 grant for Hero Dataset contributions does not relicense Wikipedia content or remove existing upstream requirements.
