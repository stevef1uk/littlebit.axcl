// Isolated draft-only adapter for the existing M44C decoder.
#define main m44c_original_main
#include "../benchmarks/m44c/native.cpp"
#undef main

int main(int argc, char** argv) {
  if (argc != 3) {
    cerr << "usage: npu05b_native_worker MODEL_DIR VALID_IDS\n";
    return 2;
  }
  bool initialized = false;
  bool engine_initialized = false;
  int result = 0;
  try {
    ck(axclInit(nullptr), "init");
    initialized = true;
    axclrtDeviceList devices{};
    ck(axclrtGetDeviceList(&devices), "devices");
    if (devices.num != 1) throw runtime_error("expected one AXCL device");
    ck(axclrtSetDevice(devices.devices[0]), "device");
    ck(axclrtEngineInit(AXCL_VNPU_DISABLE), "engine");
    engine_initialized = true;
    {
      Decoder draft(argv[1], false, read_ids(argv[2]));
      cout << "READY\n" << flush;
      string line;
      while (getline(cin, line)) {
        istringstream input(line);
        string command;
        if (!(input >> command)) throw runtime_error("empty request");
        if (command == "QUIT") {
          string extra;
          if (input >> extra) throw runtime_error("invalid quit");
          break;
        }
        if (command == "RESET") {
          string extra;
          if (input >> extra) throw runtime_error("invalid reset");
          draft.reset();
          cout << "OK " << draft.pos << '\n' << flush;
        } else if (command == "PREFILL") {
          vector<unsigned> tokens;
          unsigned token;
          while (input >> token) tokens.push_back(token);
          if (!input.eof() || tokens.empty()) throw runtime_error("invalid prefill");
          unsigned next = draft.prefill(tokens);
          cout << "TOKEN " << next << " " << draft.pos << '\n' << flush;
        } else if (command == "DECODE") {
          unsigned token;
          string extra;
          if (!(input >> token) || input >> extra) throw runtime_error("invalid decode");
          unsigned next = draft.decode(token);
          cout << "TOKEN " << next << " " << draft.pos << '\n' << flush;
        } else if (command == "ROLLBACK") {
          unsigned pos;
          string extra;
          if (!(input >> pos) || input >> extra || pos > draft.pos)
            throw runtime_error("invalid rollback");
          draft.pos = pos;
          cout << "OK " << draft.pos << '\n' << flush;
        } else {
          throw runtime_error("unknown command: " + command);
        }
      }
    }
  } catch (const exception& error) {
    cerr << "ERROR " << error.what() << '\n';
    result = 1;
  }
  if (engine_initialized && axclrtEngineFinalize()) result = 1;
  if (initialized && axclFinalize()) result = 1;
  return result;
}
