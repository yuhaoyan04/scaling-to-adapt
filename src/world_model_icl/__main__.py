"""Reader-facing commands for the released scientific pipeline."""
import importlib,sys
COMMANDS={
 "generate":"world_model_icl.cli.generate_data",
 "train":"world_model_icl.cli.train_world_model",
 "head":"world_model_icl.cli.train_distance_head",
 "predict":"world_model_icl.cli.evaluate_prediction",
 "navigate":"world_model_icl.cli.evaluate_navigation",
 "random":"world_model_icl.cli.evaluate_random_policy",
 "profile":"world_model_icl.cli.profile_compute",
 "loss":"world_model_icl.cli.evaluate_loss",
 "accuracy":"world_model_icl.cli.measure_strict_accuracy",
 "training-curves":"world_model_icl.cli.measure_training_progress",
 "retrieval":"world_model_icl.cli.evaluate_transition_retrieval",
 "select-baseline":"world_model_icl.cli.select_adaptation_baseline",
 "reproduce":"world_model_icl.release",
 "recipes":"world_model_icl.release",
 "commands":"world_model_icl.release",
 "verify":"world_model_icl.release",
}
def main():
 if len(sys.argv)<2 or sys.argv[1]in ["-h","--help"]:
  print("Usage: wm-icl COMMAND [arguments]\n\n"+"\n".join(COMMANDS));return
 command=sys.argv[1]
 if command not in COMMANDS:raise SystemExit("Unknown command: "+command)
 sys.argv=["wm-icl "+command,*sys.argv[2:]]
 if command in ["recipes","commands","verify","reproduce"]:sys.argv.insert(1,command)
 importlib.import_module(COMMANDS[command]).main()
if __name__=="__main__":main()
