The flowsheet editor's unit form has a name field for each output stream,
suggesting the names a plant evaluation reads (effluent, wastage, ras,
internal_recycle); studies and their results then show the stream by that name.
All five tabs of the editor's side panel now fit without scrolling. Spec files,
studies and results summaries no longer contain YAML anchors (`&id001`) where two
entries hold the same value, and a spec leaves out unset influent and effluent
endpoints instead of writing them as `null`.
