int hx_umbilicus_main(int argc, char **argv);
int hx_curl_main(int argc, char **argv);

int curl_command(int argc, char **argv) {
    need(argc == 2 || argc == 3, "usage: curl SCROLL SCAN [1|-1]");
    char *args[] = {"curl", "curl", argv[0], argv[1], argc == 3 ? argv[2] : 0, 0};
    return hx_curl_main(argc + 2, args);
}

int umbilicus_command(int argc, char **argv) {
    char *args[argc + 2];
    args[0] = "umbilicus";
    memcpy(args + 1, argv, (argc + 1) * sizeof(*argv));
    return hx_umbilicus_main(argc + 1, args);
}
