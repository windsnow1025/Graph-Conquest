import type {BattleData} from "../lib/GameAPI";
import type {Command} from "../ai/Commands";
import {armyIdOf, battleUnits, actingSide} from "../api/Armies";

export function oneVsOne(battle: BattleData): boolean {
  return battle.attackerArmies.length === 1 && battle.defenderArmies.length === 1;
}

/** With one army against one army, the army of the side to act attacks the other with all its units in the battle. */
export function wholeAttack(battle: BattleData): Command {
  const {player, armies: [army]} = actingSide(battle);
  const targetId = player === battle.attackerPlayer
    ? armyIdOf(battle.defenderPlayer.name, battle.defenderArmies[0])
    : armyIdOf(battle.attackerPlayer.name, battle.attackerArmies[0]);
  return {type: "allocate", armyId: armyIdOf(player.name, army), allocations: [{targetId, count: battleUnits(army).length}]};
}
