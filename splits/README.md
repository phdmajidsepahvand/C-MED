# Subject assignment files

The CSVs are exported from the fixed subject groups and rotating validation
rule in the repository configuration. Each fold's outer partitions are
disjoint. The same plan applies to all five configured seeds.

DEAP Teacher partitions additionally restrict subjects to IDs 1–22 and reserve
20–22 as Fold 1 internal Teacher validation. MAHNOB-HCI Teacher eligibility
is determined from actual paired windows, so the final Teacher assignment
must be exported by training from the verified prepared manifest.

These are manuscript-based split plans, not records of the original runs.
Actual training writes its own split records to outputs/splits.
