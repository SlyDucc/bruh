"""Check the GPU launch counter on small program texts."""

import pytest
from check_stage1_gpu import computations, launches

PROGRAM = """HloModule m, is_scheduled=true

%body (p: (s32[], f32[4])) -> (s32[], f32[4]) {
  %p = (s32[], f32[4]{0}) parameter(0)
  %x = f32[4]{0} get-tuple-element(%p), index=1
  %f.1 = f32[4]{0} fusion(%x), kind=kLoop, calls=%inner
  %f.2 = (s32[], /*index=1*/f32[4]{0}) fusion(%f.1), kind=kLoop, calls=%inner
}

%short (p: f32[4]) -> f32[4] {
  ROOT %copy.1 = f32[4]{0} copy(%p)
}

%long (p: f32[4]) -> f32[4] {
  %sort.1 = f32[4]{0} sort(%p), dimensions={0}
  ROOT %copy.2 = f32[4]{0} copy(%sort.1)
}

ENTRY %main (a: f32[4]) -> f32[4] {
  %a = f32[4]{0} parameter(0)
  %w = (s32[], f32[4]{0}) while(%a), condition=%c, body=%body, backend_config={"known_trip_count":{"n":"5"}}
  %call.1 = f32[4]{0} call(%a), to_apply=%long
  ROOT %cond = f32[4]{0} conditional(%i, %a, %a), branch_computations={%short, %long}
}
"""


def test_loops_calls_and_branches_count():
    assert launches(*computations(PROGRAM)) == 5 * 2 + 2 + (1 + 2)


def test_loop_without_trip_count_fails():
    with pytest.raises(ValueError, match="trip count"):
        launches(*computations(PROGRAM.replace("known_trip_count", "other")))
