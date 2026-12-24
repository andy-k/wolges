#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<"EOF"
usage:
  mkdir t
  cd t
  cp -ip ../.../CSW24.kwg .
  ../genblend.sh --preset english --recipe 3x256,2048 \
    --generations 10000000,10000000 --weight 0.5
usage 2: (a game whose word graph is a .kbwg)
  cp -ip ../.../DSW25.kbwg .
  ../genblend.sh --preset dutch --recipe 3x256,2048 \
    --generations 10000000,10000000 --weight 0.5
usage 3: (spell out the self-play generations: games[:min_samples_per_rack])
  ../genblend.sh --preset english --recipe 3x256,2048 \
    --generations 100000000:500,100000000:1000 --weight 0.5
usage 4: (a small run of every stage)
  ../genblend.sh --recipe 64,256 --preset english --generations 200000:100,200000:200 \
    --weight 0.5
usage 5: (jumbled rules, whose word graph is a .kad)
  cp -ip ../.../CSW24.kad .
  ../genblend.sh --preset english --rules jumbled --recipe 3x256,2048 \
    --generations 10000000,10000000 --weight 0.5
usage 6: (no self-play: the two censuses blended, W of the weighted one)
  ../genblend.sh --preset english --recipe 3x256,2048 --census-blend W
options (--recipe always, and --generations and --weight unless --census-blend,
each given: none has a default; each switch, a flag with no value, also takes
its twin: --no-lean for --lean; the later of the two wins):
  --generations N[:S],...
                    the self-play generations, comma separated, each a game
                    count N, or N:S to force every rack to S samples (for
                    example 10000000,10000000).
  --recipe RECIPE   board counts for the census, comma separated, each N or KxN
                    (K generations of N boards) (for example 3x256,2048).
  --completion-weights  weight the census by draws after setting aside the
                    leave.
  --per-board-centering  center leaves on their own board in the census.
                    A folder's tables keep the census options they were made
                    with (census.estimator); other options need a fresh one.
  --weight W        how much of the self-play table to take in the blend: 0 is
                    the census alone, 1 self-play alone (for example 0.5).
  --census-blend W  play no self-play: run the census twice, as given
                    (census.klv2) and with --completion-weights
                    (census-weighted.klv2), and blend them, W of the second:
                    0 is the first alone, 1 the second alone. No default.
  --census-seed SEED  fix the census's seed. Omitted means the census picks one
                    and prints it.
  --seed SEED       fix the self-play generations' seeds: SEED for the first,
                    one more for each after it. Omitted means each picks one
                    and prints it.
  --threads N       worker threads for every leave run (default: every core).
  --lean            play the games with the lean arm (less memory, slower).
  --racks           before each self-play generation, make the rack table of
                    the leaves it plays with (leave racks, named as the leaves
                    with .krt, kept to go on with; about 313 MB for an English
                    bag) and play with it, faster on a classic game.
  --leave-bin PATH  run this leave binary (a profile-guided build, say) in
                    place of cargo run --release --bin leave.
  the game, as leave takes it (see leave --help): --preset NAME (default:
  english) or --preset-file FILE, --tiles NAME or --tiles-file FILE,
  --board NAME or --board-file FILE, and each rules key of a preset file:
  --rules classic|jumbled|woadwage|jumbled-woadwage, --rack-size N,
  --players N, --played-bonus TILES:POINTS,..., --zeros-to-end N,
  --passes-to-end N, --[no-]zeros-can-end-empty-board,
  --[no-]challenges-are-passes, --[no-]exchanges-are-zeros,
  --exchanges N|unlimited, --exchange-limit N, --[no-]going-out-doubles.
  buildlex reads the leaves with --tiles or --tiles-file, else the preset's
  tiles.
the first usage's run: the census recipe 3x256,2048, then two self-play
generations of 10 million games each, with no rack forced, then a
half-and-half blend.
EOF
}

if [ "$#" -eq 0 ]; then
  usage
  exit 2
fi

recipe=""
generations=""
weight=""
census_blend=""
census_seed=""
seed=""
threads=""
preset=""
preset_file=""
tiles=""
tiles_file=""
rules=""
game_options=()
completion_weights=false
per_board_centering=false
lean_mode=""
racks_mode=""
leave_bin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --generations)
      generations="${2:?--generations needs a list}"
      shift 2
      ;;
    --recipe)
      recipe="${2:?--recipe needs a board count list}"
      shift 2
      ;;
    --completion-weights)
      completion_weights=true
      shift
      ;;
    --no-completion-weights)
      completion_weights=false
      shift
      ;;
    --per-board-centering)
      per_board_centering=true
      shift
      ;;
    --no-per-board-centering)
      per_board_centering=false
      shift
      ;;
    --weight)
      weight="${2:?--weight needs a number}"
      shift 2
      ;;
    --census-blend)
      census_blend="${2:?--census-blend needs a number}"
      shift 2
      ;;
    --census-seed)
      census_seed="${2:?--census-seed needs a number}"
      shift 2
      ;;
    --seed)
      seed="${2:?--seed needs a number}"
      shift 2
      ;;
    --threads)
      threads="${2:?--threads needs a number}"
      shift 2
      ;;
    --lean)
      lean_mode=1
      shift
      ;;
    --no-lean)
      lean_mode=""
      shift
      ;;
    --racks)
      racks_mode=1
      shift
      ;;
    --no-racks)
      racks_mode=""
      shift
      ;;
    --leave-bin)
      leave_bin="${2:?--leave-bin needs a path}"
      shift 2
      ;;
    --preset)
      preset="${2:?--preset needs a name}"
      shift 2
      ;;
    --preset-file)
      preset_file="${2:?--preset-file needs a file}"
      shift 2
      ;;
    --tiles)
      tiles="${2:?--tiles needs a name}"
      game_options+=(--tiles "$tiles")
      shift 2
      ;;
    --tiles-file)
      tiles_file="${2:?--tiles-file needs a file}"
      game_options+=(--tiles-file "$tiles_file")
      shift 2
      ;;
    --rules)
      rules="${2:?--rules needs a value}"
      game_options+=(--rules "$rules")
      shift 2
      ;;
    --board | --board-file | --rack-size | --players | --played-bonus | --zeros-to-end | --passes-to-end | --exchanges | --exchange-limit)
      game_options+=("$1" "${2:?$1 needs a value}")
      shift 2
      ;;
    --zeros-can-end-empty-board | --no-zeros-can-end-empty-board | --challenges-are-passes | --no-challenges-are-passes | --exchanges-are-zeros | --no-exchanges-are-zeros | --going-out-doubles | --no-going-out-doubles)
      game_options+=("$1")
      shift
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option $1" >&2
      exit 2
      ;;
  esac
done
# the preset by name (english if neither is given) or the preset file; leave
# refuses both
leave_options=()
if [ "$preset" ] || [ ! "$preset_file" ]; then
  preset="${preset:-english}"
  leave_options+=(--preset "$preset")
fi
if [ "$preset_file" ]; then
  leave_options+=(--preset-file "$preset_file")
fi
leave_options+=("${game_options[@]}")

# the leave binary given, else cargo's release build of it
run_leave() {
  if [ "$leave_bin" ]; then
    "$leave_bin" "$@"
  else
    cargo run --release --bin leave -- "$@"
  fi
}

if [ "$seed" ] && ! [[ "$seed" =~ ^[0-9]+$ ]]; then
  echo "invalid seed: $seed" >&2
  exit 1
fi

if [ "$census_blend" ]; then
  if [ "$completion_weights" = true ]; then
    echo "--census-blend runs the census with and without --completion-weights: drop --completion-weights" >&2
    exit 1
  fi
  if [ "$weight" ]; then
    echo "--census-blend takes its own weight: drop --weight" >&2
    exit 1
  fi
  if [ "$seed" ]; then
    echo "--census-blend plays no self-play: drop --seed" >&2
    exit 1
  fi
  if [ "$generations" ]; then
    echo "--census-blend plays no self-play: drop --generations" >&2
    exit 1
  fi
fi

# the census recipe, and with self-play its generations and the blend's
# weight: each given, none having a default
if [ ! "$recipe" ]; then
  echo "--recipe is missing: give the census's board counts, for example --recipe 3x256,2048" >&2
  exit 1
fi
if [ ! "$census_blend" ]; then
  if [ ! "$generations" ]; then
    echo "--generations is missing: give the self-play generations, for example --generations 10000000,10000000" >&2
    exit 1
  fi
  if [ ! "$weight" ]; then
    echo "--weight is missing: give the self-play table's part of the blend, for example --weight 0.5" >&2
    exit 1
  fi
fi

# a preset line's value as the game reads it: where it holds a quote or a
# backslash, the one word sh reads in it, quotes and backslashes taken as sh
# takes them (as the shell's preset save writes a file's name); else, or
# where it is not one whole word, as written
preset_value() {
  local value="$1" word="" quote="" c i
  case "$value" in
    *[\'\"\\]*) ;;
    *)
      printf '%s\n' "$value"
      return
      ;;
  esac
  for ((i = 0; i < ${#value}; i++)); do
    c="${value:i:1}"
    if [ "$quote" = "'" ]; then
      if [ "$c" = "'" ]; then quote=""; else word+="$c"; fi
    elif [ "$quote" = '"' ]; then
      if [ "$c" = '"' ]; then
        quote=""
      elif [ "$c" = '\' ] && [[ "${value:i+1:1}" == [\\\"\$\`] ]]; then
        i=$((i + 1))
        word+="${value:i:1}"
      else
        word+="$c"
      fi
    else
      case "$c" in
        \' | \") quote="$c" ;;
        \\)
          if [ $((i + 1)) -ge "${#value}" ]; then
            printf '%s\n' "$value"
            return
          fi
          i=$((i + 1))
          word+="${value:i:1}"
          ;;
        [[:space:]])
          printf '%s\n' "$value"
          return
          ;;
        *) word+="$c" ;;
      esac
    fi
  done
  if [ "$quote" ]; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "$word"
  fi
}

# buildlex reads the leaves with the game's tiles: --tiles or --tiles-file,
# else the preset's (a bundled preset's tiles have its name, less a jumbled-
# or woadwage- in front, those presets playing another game on the same
# tiles; a preset file names its own, bundled by tiles or a file by
# tiles-file, an absolute path as it is and any other from the preset file's
# directory, as leave reads it)
if [ "$tiles_file" ]; then
  buildlex_tiles=(--tiles-file "$tiles_file")
elif [ "$tiles" ]; then
  buildlex_tiles=(--tiles "$tiles")
elif [ "$preset_file" ]; then
  preset_tiles="$(preset_value "$(sed -n 's/^tiles //p' "$preset_file" | head -1)")"
  preset_tiles_file="$(preset_value "$(sed -n 's/^tiles-file //p' "$preset_file" | head -1)")"
  if [ "$preset_tiles_file" ]; then
    case "$preset_tiles_file" in
      /* | [A-Za-z]:[/\\]*) ;;
      *) preset_tiles_file="$(dirname "$preset_file")/$preset_tiles_file" ;;
    esac
    buildlex_tiles=(--tiles-file "$preset_tiles_file")
  elif [ "$preset_tiles" ]; then
    buildlex_tiles=(--tiles "$preset_tiles")
  else
    echo "$preset_file names no tiles: give --tiles or --tiles-file" >&2
    exit 1
  fi
else
  preset_tiles="${preset#jumbled-}"
  buildlex_tiles=(--tiles "${preset_tiles#woadwage-}")
fi

# the self-play generations, one a word, unless the census blend plays none
if [ "$census_blend" ]; then
  set --
else
  IFS=, read -r -a generation_list <<<"$generations"
  set -- "${generation_list[@]}"
fi

kwg=""
for x in *.kwg *.kbwg *.kad; do
  if [ ! -f "$x" ]; then
    :
  elif [ ! "$kwg" ]; then
    kwg="$x"
  else
    echo "there must be exactly 1 kwg, kbwg, or kad here (found multiple)" >&2
    exit 1
  fi
done
if [ ! "$kwg" ]; then
  echo "there must be exactly 1 kwg, kbwg, or kad here (found none)" >&2
  exit 1
fi
# the game's rules: --rules, else the preset file's, else a bundled preset's
# (jumbled for a jumbled- one)
game_rules="$rules"
if [ ! "$game_rules" ]; then
  if [ "$preset_file" ]; then
    game_rules="$(preset_value "$(sed -n 's/^rules //p' "$preset_file" | head -1)")"
  elif [ "$preset" != "${preset#jumbled-}" ]; then
    game_rules="jumbled"
  fi
fi
if [ "$kwg" != "${kwg%.kad}" ] && [ "$game_rules" = "${game_rules#jumbled}" ]; then
  echo "$kwg is for jumbled rules: add --rules jumbled" >&2
  exit 1
fi

kbwg_flag=""
if [ "$kwg" != "${kwg%.kbwg}" ]; then
  kbwg_flag="--kbwg"
fi

echo "$kwg"

for full_arg in "$@"; do
  before_colon="${full_arg%%:*}"
  if [ "${before_colon}" != "$[${before_colon} + 0]" ]; then
    echo "invalid number of games: ${before_colon}" >&2
    exit 1
  fi
  if [ "${full_arg}" != "${before_colon}" ]; then
    after_colon="${full_arg#*:}"
    if [ "${after_colon}" != "$[${after_colon} + 0]" ]; then
      echo "invalid number of samples: ${after_colon}" >&2
      exit 1
    fi
  fi
done

census_subcommand="census"
autoplay_subcommand="autoplay-summarize-only"
generate_subcommand="generate"
buildlex_subcommand="klv"
blend_subcommand="blend"

census_options=()
if [ "$completion_weights" = true ]; then
  census_options+=(--completion-weights)
fi
if [ "$per_board_centering" = true ]; then
  census_options+=(--per-board-centering)
fi
estimator="completion-weights=$completion_weights per-board-centering=$per_board_centering"
if [ -e census.estimator ]; then
  if [ "$(cat census.estimator)" != "$estimator" ]; then
    echo "census.estimator says $(cat census.estimator), not $estimator: use a fresh output folder" >&2
    exit 1
  fi
elif [ "${#census_options[@]}" -gt 0 ] && { [ -e census.klv2 ] || [ -e census-weighted.klv2 ] || compgen -G 'leaves[0-9]*.klv2' >/dev/null; }; then
  echo "the tables here may be from other census options: use a fresh output folder" >&2
  exit 1
else
  printf '%s\n' "$estimator" >census.estimator
fi

# the census stamps its output with the run; copy it to a fixed name
if [ ! -e census.klv2 ]; then
  time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} \
    "$census_subcommand" ${lean_mode:+--lean} "${census_options[@]}" "$kwg" - - "$recipe" ${census_seed:+--seed "$census_seed"}
  census_file="$(ls -1td census-leaves-*.klv2 2>/dev/null | head -1)"
  if [ ! "$census_file" ]; then
    echo "the census wrote no klv" >&2
    exit 1
  fi
  echo "$census_file"
  cp -ipv "$census_file" census.klv2
fi

if [ "$census_blend" ]; then
  if [ ! -e census-weighted.klv2 ]; then
    time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} \
      "$census_subcommand" ${lean_mode:+--lean} --completion-weights "${census_options[@]}" "$kwg" - - "$recipe" ${census_seed:+--seed "$census_seed"}
    census_file="$(ls -1td census-leaves-*.klv2 2>/dev/null | head -1)"
    if [ ! "$census_file" ]; then
      echo "the census wrote no klv" >&2
      exit 1
    fi
    echo "$census_file"
    cp -ipv "$census_file" census-weighted.klv2
  fi
  time cargo run --release --bin buildlex -- "${buildlex_tiles[@]}" "$blend_subcommand" \
    census.klv2 census-weighted.klv2 "$census_blend" blend.klv2
  echo "blend.klv2 takes ${census_blend} of census-weighted.klv2 and the rest of census.klv2"
  ls -l census.klv2 census-weighted.klv2 blend.klv2
  exit 0
fi

# self-play, each generation seeded by the table before it
last_leave="census.klv2"
num_processed=0
for full_arg in "$@"; do
  let num_processed=num_processed+1
  before_colon="${full_arg%%:*}"
  if [ "${full_arg}" != "${before_colon}" ]; then
    after_colon="${full_arg#*:}"
  else
    after_colon="0"
  fi

  # continue from previous run if found
  if [ -e "leaves${num_processed}.klv2" ]; then
    echo "leaves${num_processed}.klv2 exists, keeping it"
    last_leave="leaves${num_processed}.klv2"
    continue
  fi

  gen_seed=""
  if [ "$seed" ]; then
    gen_seed="$[seed + num_processed - 1]"
  fi
  # the rack table of the leaves this generation plays with
  racks_flag=()
  if [ "$racks_mode" ]; then
    # named as its leaves, so a run going on after a stop plays with the one
    # these leaves made, as it plays with the leaves
    krt="${last_leave%.*}.krt"
    if [ ! -e "$krt" ]; then
      time run_leave "${leave_options[@]}" ${threads:+--threads "$threads"} racks "$last_leave" "$krt"
    fi
    racks_flag=(--krt "$krt")
  fi
  time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} \
    "$autoplay_subcommand" --no-logs ${lean_mode:+--lean} "${racks_flag[@]}" "$kwg" "$last_leave"{,} "$before_colon" --min-samples "$after_colon" ${gen_seed:+--seed "$gen_seed"}
  log_file="$(ls -1td summary-log-* | head -1 | cut -f2- -d-)"
  echo "$log_file"
  mv -fv "summary-${log_file}" "summary${num_processed}.csv"
  time run_leave "${leave_options[@]}" ${threads:+--threads "$threads"} \
    "$generate_subcommand" "summary${num_processed}.csv" "leaves${num_processed}.csv"
  time cargo run --release --bin buildlex -- "${buildlex_tiles[@]}" "$buildlex_subcommand" \
    "leaves${num_processed}".{csv,klv2}
  last_leave="leaves${num_processed}.klv2"
done

# the blend
time cargo run --release --bin buildlex -- "${buildlex_tiles[@]}" "$blend_subcommand" \
  census.klv2 "$last_leave" "$weight" blend.klv2
echo "blend.klv2 takes ${weight} of ${last_leave} and the rest of census.klv2"
ls -l census.klv2 "$last_leave" blend.klv2
