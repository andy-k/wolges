#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<"EOF"
usage 1:
  mkdir t
  cd t
  cp -ip ../.../CSW24.kwg .
  ../genleaves.sh [options] --preset super-english 2000000 2000000 2000000
usage 2:
  mkdir t
  cd t
  cp -ip ../.../NSF20.kwg .
  ../genleaves.sh [options] --preset norwegian 2000000 2000000 2000000
usage 3: (same as usage 2 but sample different number of games)
  ../genleaves.sh [options] --preset norwegian 1000000 2000000 3000000
usage 4: (number of number of games does not have to be 3, minimum is 1)
  ../genleaves.sh [options] --preset norwegian 100 300 600 1000
usage 2b: (same as usage 2, just use a .kbwg file instead of .kwg)
  mkdir t
  cd t
  cp -ip ../.../DSW25.kbwg .
  ../genleaves.sh [options] --preset dutch 2000000 2000000 2000000
usage 2c:
  ../genleaves.sh [options] --preset norwegian 2000000:100 2000000:500 2000000:1000
bash allows this syntax:
  ../genleaves.sh [options] --preset norwegian 2000000{,,}
  ../genleaves.sh [options] --preset norwegian {1..3}000000
  ../genleaves.sh [options] --preset norwegian {1,3,6,10}00
  ../genleaves.sh [options] --preset norwegian 2000000:{100,500,1000}
options (each switch, a flag with no value, also takes its twin: --no-full for
--full, --forcing for --no-forcing; the later of the two wins):
  --full        generate full-rack leaves
  --klv-format N  the klv buildlex writes: 2 (klv2), 1 (klv, not recommended),
                or 16 (klv16) (default: 2)
  --logs        log complete games (not recommended if not needed)
  --no-forcing  disable full-rack forcing (on by default for autoplay). by
                default the autoplay path forces each undersampled full rack to
                the per-gen :min (defaulting :min to 1 = cover each
                globally-possible rack once) with impossible-tolerant placement.
                --no-forcing reverts to plain natural-rack sampling. ignored
                under --gilles.
  --threads N   worker threads for every leave run (default: every core)
  --seed SEED   fix each generation's seed: SEED for the first, one more for
                each after it (default: each picks one and prints it)
  --gilles      collect samples via GillesB board sampling instead
                of autoplay. each count is a number of games.
  --draws N     with --gilles, the groups drawn at each snapshot, the least
                likely kept (leave gilles --draws; needed with --gilles)
  --census      collect samples via census board sampling instead of
                autoplay: a board from each game, every full rack drawable
                from its unseen tiles valued on it. a count's :N keeps its
                generation sampling until every full rack is valued on N
                boards. each generation's table also values the full racks
                (generate-full), which the next plays with; unless --full, the
                last one's leaves without them are written too, as
                leavesN-nonfull.
  --completion-weights  with --census, value each leave on each board by
                the draws from that board's unseen tiles completing it after
                setting it aside, averaged over the boards; generate then
                takes the summaries' rows as leaves (--leave-rows)
  --per-board-centering  with --census, subtract each board's fresh-rack
                mean before averaging
  --min-boards N  with --census, keep the last generation given sampling
                boards until every full rack drawable from the tiles is valued
                on N boards
  --lean        play the games with the lean arm (less memory, slower)
  --racks       before each generation's games, make the rack table of the
                leaves they play with (leave racks, named as the leaves with
                .krt, kept to go on with; about 313 MB for an English bag) and
                play with it, faster on a classic game; none for the first
                generation, which plays with no leaves
  --leave-bin PATH  run this leave binary (a profile-guided build, say) in
                place of cargo run --release --bin leave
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
EOF
}

full_mode=""
klv_format="2"
logs_mode=""
gilles_mode=""
draws=""
census_mode=""
completion_weights=""
per_board_centering=""
min_boards=""
no_forcing_mode=""
lean_mode=""
racks_mode=""
leave_bin=""
threads=""
seed=""
preset=""
preset_file=""
tiles=""
tiles_file=""
rules=""
game_options=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --)
      shift
      break
      ;;
    --full)
      full_mode=1
      shift
      ;;
    --no-full)
      full_mode=""
      shift
      ;;
    --klv-format)
      klv_format="${2:?--klv-format needs 1, 2, or 16}"
      shift 2
      ;;
    --logs)
      logs_mode=1
      shift
      ;;
    --no-logs)
      logs_mode=""
      shift
      ;;
    --gilles)
      gilles_mode=1
      shift
      ;;
    --no-gilles)
      gilles_mode=""
      shift
      ;;
    --draws)
      draws="${2:?--draws needs a number}"
      shift 2
      ;;
    --census)
      census_mode=1
      shift
      ;;
    --no-census)
      census_mode=""
      shift
      ;;
    --completion-weights)
      completion_weights=1
      shift
      ;;
    --no-completion-weights)
      completion_weights=""
      shift
      ;;
    --per-board-centering)
      per_board_centering=1
      shift
      ;;
    --no-per-board-centering)
      per_board_centering=""
      shift
      ;;
    --min-boards)
      min_boards="${2:?--min-boards needs a number}"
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
    --no-forcing)
      no_forcing_mode=1
      shift
      ;;
    --forcing)
      no_forcing_mode=""
      shift
      ;;
    --threads)
      threads="${2:?--threads needs a number}"
      shift 2
      ;;
    --seed)
      seed="${2:?--seed needs a number}"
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
    -*)
      echo "unknown option $1" >&2
      exit 2
      ;;
    *)
      break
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

# the census's switches, and the rows generate then reads
census_options=()
leave_rows_flag=""
if [ "$completion_weights" ]; then
  census_options+=(--completion-weights)
  leave_rows_flag="--leave-rows"
fi
if [ "$per_board_centering" ]; then
  census_options+=(--per-board-centering)
fi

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

case "$klv_format" in
  1) klv_ext="klv" ;;
  2) klv_ext="klv2" ;;
  16) klv_ext="klv16" ;;
  *)
    echo "--klv-format takes 1, 2, or 16, not $klv_format" >&2
    exit 2
    ;;
esac

forcing_on=""
if [ -z "$gilles_mode" ] && [ -z "$census_mode" ] && [ -z "$no_forcing_mode" ]; then
  forcing_on=1
fi

if [ "$#" -lt 1 ]; then
  usage
  exit 2
fi

if [ "$gilles_mode" ] && [ -z "$draws" ]; then
  echo "--gilles needs --draws N" >&2
  exit 2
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
    echo "invalid number: ${before_colon}" >&2
    exit 1
  fi
  if [ "${full_arg}" != "${before_colon}" ]; then
    if [ "$gilles_mode" ]; then
      echo "invalid number: ${full_arg}" >&2
      exit 1
    fi
    after_colon="${full_arg#*:}"
    if [ "${after_colon}" != "$[${after_colon} + 0]" ]; then
      echo "invalid number: ${after_colon}" >&2
      exit 1
    fi
  fi
done

autoplay_subcommand="autoplay-summarize"
gilles_subcommand="gilles"
census_subcommand="census"
generate_subcommand="generate"
games_log_flag=""
if [ ! "$logs_mode" ]; then
  autoplay_subcommand="${autoplay_subcommand}-only"
  games_log_flag="--no-logs"
fi
if [ "$full_mode" ] || [ "$census_mode" ]; then
  generate_subcommand="${generate_subcommand}-full"
fi

num_processed=0
last_leave="-"

# continue from previous run if found
while :; do
  if [ -e "leaves$[num_processed + 1].${klv_ext}" ]; then
    last_leave="leaves$[num_processed + 1].${klv_ext}"
    let num_processed=num_processed+1
  else
    break
  fi
done

counts_left="$#"
for full_arg in "$@"; do
  counts_left=$[counts_left - 1]
  before_colon="${full_arg%%:*}"
  if [ "${full_arg}" != "${before_colon}" ]; then
    after_colon="${full_arg#*:}"
  else
    if [ "$forcing_on" ]; then
      after_colon="1"
    else
      after_colon="0"
    fi
  fi

  effective_generate_subcommand="${generate_subcommand}"
  leave_name="leaves"

  # each generation's seed, the same whether or not an earlier run stopped
  gen_seed=""
  if [ "$seed" ]; then
    gen_seed="$[seed + num_processed]"
  fi

  # the rack table of the leaves this generation plays with
  racks_flag=()
  if [ "$racks_mode" ] && [ -z "$census_mode" ] && [ "$last_leave" != "-" ]; then
    # named as its leaves, so a run going on after a stop plays with the one
    # these leaves made, as it plays with the leaves
    krt="${last_leave%.*}.krt"
    if [ ! -e "$krt" ]; then
      time run_leave "${leave_options[@]}" ${threads:+--threads "$threads"} racks "$last_leave" "$krt"
    fi
    racks_flag=(--krt "$krt")
  fi

  if [ "$census_mode" ]; then
    # --min-boards tops up the last generation given
    min_boards_flag=()
    if [ "$min_boards" ] && [ "$counts_left" -eq 0 ]; then
      min_boards_flag=(--min-boards "$min_boards")
    fi
    # a count's :N keeps its own generation sampling so
    if [ "${full_arg}" != "${before_colon}" ]; then
      min_boards_flag=(--min-boards "$after_colon")
    fi
    time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} "$census_subcommand" ${lean_mode:+--lean} "${census_options[@]}" "${min_boards_flag[@]}" "$kwg" "$last_leave"{,} "$before_colon" ${gen_seed:+--seed "$gen_seed"}
    summary_file="$(ls -1td census-summary-* | head -1)"
    echo "$summary_file"
    mv -fv "$summary_file" "summary${num_processed}.csv"
    # the census's own tables of the generation, written over each time
    mv -fv "$(ls -1td census-gen-*.klv2 | head -1)" census-gen.klv2
    mv -fv "$(ls -1td census-leaves-*.csv | head -1)" census-leaves.csv
    mv -fv "$(ls -1td census-leaves-*.klv2 | head -1)" census-leaves.klv2
  elif [ "$gilles_mode" ]; then
    time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} "$gilles_subcommand" ${lean_mode:+--lean} "${racks_flag[@]}" --draws "$draws" "$kwg" "$last_leave"{,} "$before_colon" ${gen_seed:+--seed "$gen_seed"}
    summary_file="$(ls -1td gilles-summary-* | head -1)"
    echo "$summary_file"
    mv -fv "$summary_file" "summary${num_processed}.csv"
  else
    time run_leave "${leave_options[@]}" ${kbwg_flag:+"$kbwg_flag"} ${threads:+--threads "$threads"} "$autoplay_subcommand" ${games_log_flag:+"$games_log_flag"} ${lean_mode:+--lean} "${racks_flag[@]}" "$kwg" "$last_leave"{,} "$before_colon" --min-samples "$after_colon" ${gen_seed:+--seed "$gen_seed"}
    log_file="$(ls -1td summary-log-* | head -1 | cut -f2- -d-)"
    echo "$log_file"
    mv -fv "summary-${log_file}" "summary${num_processed}.csv"
  fi
  last_leave="${leave_name}$[num_processed + 1]"
  time run_leave "${leave_options[@]}" ${threads:+--threads "$threads"} "$effective_generate_subcommand" ${leave_rows_flag:+"$leave_rows_flag"} "summary${num_processed}.csv" "${last_leave}.csv"
  time cargo run --release --bin buildlex -- "${buildlex_tiles[@]}" klv --klv-format "$klv_format" "$last_leave".{csv,"$klv_ext"}
  zip -9v result.zip "summary${num_processed}.csv" "$last_leave".{csv,"$klv_ext"}
  # the last census generation's leaves without the full racks, unless --full
  if [ "$census_mode" ] && [ ! "$full_mode" ] && [ "$counts_left" -eq 0 ]; then
    time run_leave "${leave_options[@]}" ${threads:+--threads "$threads"} generate ${leave_rows_flag:+"$leave_rows_flag"} "summary${num_processed}.csv" "${last_leave}-nonfull.csv"
    time cargo run --release --bin buildlex -- "${buildlex_tiles[@]}" klv --klv-format "$klv_format" "$last_leave"-nonfull.{csv,"$klv_ext"}
    zip -9v result.zip "$last_leave"-nonfull.{csv,"$klv_ext"}
  fi
  last_leave="${last_leave}.${klv_ext}"
  let num_processed=num_processed+1
done
