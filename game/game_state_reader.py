
import cv2
import json

from card_reader import (
    capture_screen,
    load_references,
    match_card,
    CARD_BOXES
)

from elixir_reader import read_elixir


def read_game_state():

    # Capture only once, so all information
    # comes from the same game frame.
    screen = capture_screen()

    references = load_references()

    # Read elixir
    elixir = read_elixir(screen)

    # Read the four cards
    hand = []

    for slot, (x1, y1, x2, y2) in CARD_BOXES.items():

        crop = screen[y1:y2, x1:x2]

        h, w = crop.shape[:2]

        artwork = crop[
            int(h * 0.08):int(h * 0.78),
            int(w * 0.08):int(w * 0.92)
        ]

        name, score = match_card(artwork, references)

        hand.append({
            "slot": slot,
            "card": name,
            "match_score": score
        })

    # Build game state
    state = {
        "elixir": elixir,
        "hand": hand
    }

    return state


if __name__ == "__main__":

    state = read_game_state()

    print("\n===== CURRENT GAME STATE =====")
    print(json.dumps(state, indent=4))
    print("==============================")
